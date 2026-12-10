"""Paired exploratory evidence retrieval on the clean, exact-version archive."""
import argparse
import itertools
import json
import platform
import random
import re
from collections import Counter, defaultdict
from heapq import nsmallest
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import run_qa_optimization as qa
from run_section_index_study import BM25, DATASET, INDEX, K, ROOT, complete, digest, references, tokens, write_csv, write_json

ARMS = ('bm25_global', 'bm25_scoped', 'minilm_global', 'minilm_scoped', 'rrf_global', 'rrf_scoped')


def required_chars(source, locators, excerpt):
    lines = source.splitlines(keepends=True)
    offsets = list(itertools.accumulate(map(len, lines), initial=0))
    # The archived draft separates discontiguous excerpts with blank lines.
    locators = [int(x) for x in locators.split(',')]
    quotes = excerpt.split('\n\n')
    if len(locators) != len(quotes) or len(locators) != len(set(locators)):
        raise ValueError('Each quote requires its own reference line')
    spans = []
    for number, quote in zip(locators, quotes):
        if not 1 <= number <= len(lines) or not quote or lines[number-1].count(quote) != 1:
            raise ValueError(f'Quote not unique on archived line {number}: {quote!r}')
        start = offsets[number-1] + lines[number-1].index(quote)
        spans.append(dict(start=start, end=start+len(quote), quote=quote))
    return references([spans], source), spans


def evidence_hit(required, doc, chunks):
    return complete(required, (span for c in chunks if c['document_id'] == doc for span in c['source_spans']))


def order_key(i, scores):
    return (-round(float(scores[i]), 12), i)


def fuse(left, right, eligible, k=5):
    scores = defaultdict(float)
    for ranking in (left, right):
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1/(60+rank)
    return nsmallest(k, scores.keys() or eligible, key=lambda i: order_key(i, scores))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    import os
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer, __version__ as st_version
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    index = INDEX/'clean'
    chunks_path, vectors_path = index/'chunks.jsonl', index/'embeddings.npy'
    t0 = perf_counter_ns()
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding='utf-8').splitlines()]
    docs = defaultdict(list)
    for i, c in enumerate(chunks):
        docs[c['document_id']].append(i)
    global_ids = range(len(chunks))
    bm25 = BM25(chunks, lambda c: c['indexed_text'])
    bm25_setup_ms = (perf_counter_ns()-t0)/1e6
    t0 = perf_counter_ns()
    vectors = np.load(vectors_path, allow_pickle=False)
    if vectors.shape != (len(chunks), 384) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError('Unexpected stored vector dimensions or normalization')
    model_path = ROOT/'models/embedding'
    model = SentenceTransformer(str(model_path), local_files_only=True, device='cpu')

    def encode(text):
        return model.encode(text, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

    # Check that indexed vector rows still correspond to archived text.
    sample = sorted({0, len(chunks)//2, len(chunks)-1})
    if not np.allclose(encode([chunks[i]['indexed_text'] for i in sample]), vectors[sample], atol=1e-4):
        raise ValueError('Stored MiniLM vectors do not match sample of indexed passages')
    dense_setup_ms = (perf_counter_ns()-t0)/1e6
    limits = 20

    def rank(question, arm):
        method, scope = arm.split('_')
        eligible = docs[qa.policy_in(question)] if scope == 'scoped' else global_ids
        cutoff = limits if method == 'rrf' else K
        if method != 'minilm':
            score = dict.fromkeys(eligible, 0.) if scope == 'scoped' else [0.] * len(chunks)
            for term in sorted(set(tokens(question))):
                for i, w in bm25.weights.get(term, ()):
                    if scope == 'global' or i in score:
                        score[i] += w
            lexical = nsmallest(cutoff, eligible, key=lambda i: order_key(i, score))
            if method == 'bm25':
                return lexical
        q = encode(question)
        if scope == 'global':
            sims = vectors @ q
        else:
            sims = vectors[eligible] @ q
        dense = nsmallest(cutoff, range(len(eligible)), key=lambda j: order_key(j, sims))
        semantic = [eligible[j] for j in dense]
        return semantic if method == 'minilm' else fuse(lexical, semantic, eligible)

    panel = qa.study.read_csv(args.panel)
    if len({r['question_id'] for r in panel}) != 30 or len(panel) != 30:
        raise ValueError('Expected 30 unique draft questions')
    evidence = {}
    for r in panel:
        doc = r['document_id']
        path = ROOT/r['source_path']
        if qa.policy_in(r['question']) != doc or doc not in docs or digest(path) != r['source_sha256']:
            raise ValueError(f'Policy identity or archive checksum mismatch: {doc}')
        if r['answerable'] == 'true':
            req, spans = required_chars(path.read_text(encoding='utf-8'), r['evidence_lines'], r['evidence_excerpt'])
            if not evidence_hit(req, doc, [chunks[i] for i in docs[doc]]):
                raise ValueError(f'Reference cannot be covered even by all target chunks: {r["question_id"]}')
            evidence[r['question_id']] = (req, spans, r)
    if len(evidence) != 24:
        raise ValueError('Expected 24 positive references')

    # Paired warm comparison, with a different arm at each order position over six repeats.
    for arm in ARMS:
        rank(panel[0]['question'], arm)
    rng = random.Random(2804)
    orders = list(itertools.permutations(ARMS)); rng.shuffle(orders)
    ranked, timing = {}, []
    for rep in range(len(ARMS)):
        blocks = list(enumerate(panel)); rng.shuffle(blocks)
        for i, r in blocks:
            order = orders[i]
            for pos, arm in enumerate(order[rep:]+order[:rep], 1):
                qid = r['question_id']; t = perf_counter_ns()
                ids = rank(r['question'], arm)
                timing.append(dict(question_id=qid, arm=arm, repeat=rep+1, position=pos,
                                   retrieval_ms=(perf_counter_ns()-t)/1e6))
                if (qid, arm) in ranked and ranked[qid, arm] != ids:
                    raise RuntimeError(f'Ranking changed between repeats: {qid}, {arm}')
                ranked[qid, arm] = ids
    args.out.mkdir(parents=True, exist_ok=False)
    outcomes = []
    for (qid, arm), ids in sorted(ranked.items()):
        hit = ''
        if qid in evidence:
            req, _, r = evidence[qid]
            hit = int(evidence_hit(req, r['document_id'], [chunks[i] for i in ids]))
        outcomes.append(dict(question_id=qid, arm=arm, hit=hit,
                             chunk_ids=';'.join(chunks[i]['chunk_id'] for i in ids)))
    write_csv(args.out/'rankings.csv', outcomes)
    write_csv(args.out/'timings.csv', timing)
    write_json(args.out/'reference_offsets.json', {q:s for q,(_,s,_) in evidence.items()})
    hits = {(r['question_id'],r['arm']):r['hit'] for r in outcomes if r['hit'] != ''}
    times = defaultdict(list)
    for r in timing:
        times[r['question_id'],r['arm']].append(r['retrieval_ms'])
    summary = []
    for a in ARMS:
        vals = [r['retrieval_ms'] for r in timing if r['arm'] == a]
        summary.append(dict(arm=a, hits=sum(hits[q,a] for q in evidence), evidence_n=len(evidence),
                            latency_n=len(vals), median_ms=median(vals),
                            p95_ms=quantiles(vals, n=100, method='inclusive')[94]))
    comparisons = []
    for method in ('bm25','minilm','rrf'):
        b,a = f'{method}_global',f'{method}_scoped'
        e = Counter((hits[q,b],hits[q,a]) for q in evidence)
        d = [median(times[r['question_id'],a])-median(times[r['question_id'],b]) for r in panel]
        comparisons.append(dict(method=method, gained=e[0,1], lost=e[1,0], both_hit=e[1,1],
                                both_missed=e[0,0], median_paired_ms=median(d), faster=sum(x<0 for x in d)))
    write_csv(args.out/'summary.csv', summary)
    write_csv(args.out/'paired.csv', comparisons)
    write_json(args.out/'manifest.json', dict(dataset=DATASET, status='exploratory_unsigned_panel',
        documents=len(docs), chunks=len(chunks), questions=len(panel), evidence_questions=len(evidence),
        families=len({r['family_id'] for r in panel}), positive_families=len({r['family_id'] for _,_,r in evidence.values()}),
        repeats=6, threads=1, platform=platform.platform(), numpy=np.__version__, torch=torch.__version__,
        sentence_transformers=st_version, bm25_setup_ms=bm25_setup_ms, dense_setup_ms=dense_setup_ms,
        panel_sha256=digest(args.panel), chunks_sha256=digest(chunks_path), embeddings_sha256=digest(vectors_path),
        embedding_model_files={str(f.relative_to(model_path)):digest(f) for f in sorted(model_path.rglob('*')) if f.is_file()},
        code_sha256={f.name:digest(f) for f in (Path(__file__),Path(qa.__file__),Path(qa.study.__file__))},
        generated_answers=False, order_seed=2804, rrf_depth=limits, rrf_k=60))


if __name__ == '__main__':
    main()
