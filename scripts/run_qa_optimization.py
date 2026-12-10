"""Clean-corpus, paired, CPU-only QA evaluation. See studies/qa_optimization/README.md."""
import argparse
import json
import itertools
import platform
import random
import re
from collections import defaultdict
from datetime import date
from heapq import nsmallest
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import run_section_index_study as study

ARMS = ('baseline', 'scoped', 'scoped_prompt')
SHORT = ('Use only the context. Give a short answer with a citation like [C1]. Keep required '
         'numbers, units, exceptions and AND/OR conditions. If the context does not answer, '
         'say INSUFFICIENT_EVIDENCE.')


def policy_in(question):
    pairs = re.findall(r'\bLCD\s+L(\d+)\s+version\s+(\d+)\b', question, re.I)
    if len(set(pairs)) != 1:
        raise ValueError(f'One exact LCD/version must be visible in the question: {question}')
    a, b = pairs[0]
    return f'LCD-{a}-v{b}'


def run():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--panel', type=Path, help='Human-confirmed CSV; see protocol')
    mode.add_argument('--exploratory-panel', type=Path, help='Unsigned draft; not a confirmatory evaluation')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if min(args.repeats, args.threads) < 1:
        p.error('Positive repeats and threads required')
    panel_path = args.panel or args.exploratory_panel or study.FROZEN/'data/questions.csv'
    panel = study.read_csv(panel_path)
    if args.smoke:
        panel = [r for r in panel if r['split'] == 'development' and r['answerable'] == 'true'][:2]
    if not panel or len({r['question_id'] for r in panel}) != len(panel):
        p.error('Empty panel or duplicate question IDs')
    for r in panel:
        document = policy_in(r['question'])
        if r.get('document_id') and r['document_id'] != document:
            p.error(f"Named policy differs from panel document: {r['question_id']}")
        if not args.smoke:
            if not (r.get('reference_answer','').strip() and r.get('answerable') in ('true','false')):
                p.error(f"Incomplete panel row: {r['question_id']}")
            if args.exploratory_panel:
                if r.get('review_status') != 'approved_metadata_pending' or r.get('split') != 'evaluation':
                    p.error(f"Expected a checked draft evaluation row: {r['question_id']}")
            else:
                if not (r.get('reviewer','').strip() and r.get('review_status') == 'verified_student'):
                    p.error(f"Unverified panel row: {r['question_id']}")
                date.fromisoformat(r['review_date'])
            if (r['answerable'] == 'false') != (r['reference_answer'].strip() == 'INSUFFICIENT_EVIDENCE'):
                p.error(f"Inconsistent reference: {r['question_id']}")
    import generate
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    chunks_path = study.INDEX/'clean/chunks.jsonl'
    t0 = perf_counter()
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding='utf-8').splitlines()]
    indexed = defaultdict(list)
    for i, c in enumerate(chunks):
        indexed[c['document_id']].append(i)
    bm25 = study.BM25(chunks, lambda c: c['indexed_text'])
    for r in panel:
        if policy_in(r['question']) not in indexed:
            p.error(f"Policy not in snapshot: {r['question_id']}")
    index_ms = (perf_counter()-t0)*1000
    model_path = study.ROOT/'models/generator'
    t0 = perf_counter()
    model = generate.LocalGenerator(str(model_path))
    load_ms = (perf_counter()-t0)*1000
    original = generate.INSTRUCTION

    def answer(q, arm):
        start = perf_counter()
        if arm == 'baseline':
            ranked = bm25.rank(q)
        else:
            eligible = indexed[policy_in(q)]
            scores = dict.fromkeys(eligible, 0.)
            for term in sorted(set(study.tokens(q))):
                for i, weight in bm25.weights.get(term, ()):
                    if i in scores:
                        scores[i] += weight
            ranked = nsmallest(study.K, scores, key=lambda i: (-round(scores[i],12), i))
        found = [chunks[i] for i in ranked]
        retrieved = perf_counter()
        try:
            generate.INSTRUCTION = SHORT if arm == 'scoped_prompt' else original
            prompt, used = model.prepare(q, found)
        finally:
            generate.INSTRUCTION = original
        prepared = perf_counter()
        response, = model.batch([prompt])
        generated = perf_counter()
        citations = generate.parse_citations(response, used)
        end = perf_counter()
        return dict(answer=response, citations=citations, retrieval_ms=(retrieved-start)*1000,
                    prompt_ms=(prepared-retrieved)*1000, generation_ms=(generated-prepared)*1000,
                    total_ms=(end-start)*1000), used

    args.out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(2804)
    for arm in ARMS:
        answer(panel[0]['question'], arm)
    # Shuffle question blocks; rotate each question's arm order across repeats.
    orders = list(itertools.permutations(ARMS))
    rng.shuffle(orders)
    timings, outputs = [], {}
    for repeat in range(args.repeats):
        blocks = list(enumerate(panel))
        rng.shuffle(blocks)
        shift = repeat % len(ARMS)
        pairs = []
        for i, r in blocks:
            order = orders[i % len(orders)]
            pairs.extend((r, arm) for arm in order[shift:] + order[:shift])
        for r, arm in pairs:
            result, context = answer(r['question'], arm)
            qid = r['question_id']
            timings.append(dict(question_id=qid, arm=arm, repeat=repeat+1, **result))
            if repeat == 0:
                outputs[qid, arm] = dict(question_id=qid, question=r['question'],
                    answer=result['answer'], context='\n\n'.join(
                        f"[C{i}] ({c['document_id']}) {c['indexed_text']}" for i,c in enumerate(context,1)),
                    correctness='', support='', citation_correct='', appropriate_abstention='')
            elif result['answer'] != outputs[qid, arm]['answer']:
                raise RuntimeError(f'Nondeterministic answer: {qid}, {arm}')
    items = list(outputs.items())
    rng.shuffle(items)
    blind, key = [], []
    for i, ((qid, arm), record) in enumerate(items, 1):
        bid = f'QA{i:05d}'
        blind.append(dict(blind_id=bid, **record))
        key.append(dict(blind_id=bid, question_id=qid, arm=arm))
    study.write_csv(args.out/'blind_review.csv', blind)
    study.write_csv(args.out/'identity_key.csv', key)
    study.write_csv(args.out/'timings.csv', timings)
    summary = {}
    for arm in ARMS:
        arm_rows = [r for r in timings if r['arm']==arm]
        summary[arm] = {}
        for metric in ('total_ms','retrieval_ms','prompt_ms','generation_ms'):
            vals = [r[metric] for r in arm_rows]
            summary[arm][metric] = dict(median=median(vals), p95=(quantiles(vals,n=100,method='inclusive')[94] if len(vals)>=20 else None))
    metadata = dict(smoke_only=args.smoke, exploratory_only=bool(args.exploratory_panel),
        accuracy_status='unscored', dataset=study.DATASET,
        questions=len(panel), repetitions=args.repeats, threads=args.threads, device='cpu',
        machine=platform.machine(), platform=platform.platform(), torch_version=torch.__version__,
        panel_sha256=study.digest(panel_path), chunks_sha256=study.digest(chunks_path),
        model_weights_sha256=study.digest(model_path/'model.safetensors'),
        model_files_sha256={f.name: study.digest(f) for f in sorted(model_path.iterdir()) if f.is_file()},
        code_sha256={Path(f).name: study.digest(Path(f)) for f in (__file__, study.__file__, generate.__file__)},
        arm_order_seed=2804, top_k=study.K, max_input_tokens=model.max_input_tokens,
        max_new_tokens=model.max_new_tokens, index_setup_ms=index_ms,
        model_load_ms=load_ms, baseline_instruction=original, optimized_instruction=SHORT,
        summary=summary)
    study.write_json(args.out/'summary.json', metadata)
    if args.exploratory_panel:
        print(f'Exploratory outputs saved to {args.out}; semantic accuracy is unscored.')
    else:
        print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    run()
