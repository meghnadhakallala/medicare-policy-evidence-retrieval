"""Paired BM25 heading ablation. No generation; never converts draft labels to verified labels.

Usage: python scripts/run_section_index_study.py [--reviewed verified.json --out NEW_DIR]
Reuses the original four chunk collections and damage logs. Reviewed schema is documented
in docs/reproducibility/section_index_study/PROTOCOL.md.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'studies/expanded_v2'
sys.path.insert(0, str(ROOT / 'src'))
from chunk import paragraphs

DATASET = 'expanded-provisional-fe19c6a5228f'
FROZEN = STUDY / 'data/freezes' / DATASET / 'studies/expanded_v2'
RUN = STUDY / 'results' / f'{DATASET}-evaluation' / 'runs.jsonl'
INDEX = STUDY / 'indexes' / DATASET
PANEL = ROOT / 'docs/reproducibility/thesis_v17/review_panel.csv'
DEFAULT = ROOT / 'docs/reproducibility/section_index_study'
CONDS = ['clean', *(f'missing-0.5-s{seed}' for seed in (7048,7049,7050))]
K = 5


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f: return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def tokens(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def without_heading(chunk):
    title, section, body = chunk['indexed_text'].split('\n', 2)
    if section != chunk['section'] or body != chunk['text']:
        raise ValueError(f"Unexpected indexed format: {chunk['chunk_id']}")
    return f'{title}\n{body}'


class BM25:
    def __init__(self, chunks, text):
        postings=defaultdict(list); lengths=[]
        for i,c in enumerate(chunks):
            counts=Counter(tokens(text(c))); lengths.append(sum(counts.values()))
            for term,tf in counts.items(): postings[term].append((i,tf))
        self.n=len(chunks); avg=max(1,statistics.mean(lengths)); self.weights={}
        norm=[1.5*(.25+.75*l/avg) for l in lengths]
        for term,rows in postings.items():
            idf=math.log(1+(self.n-len(rows)+.5)/(len(rows)+.5))
            self.weights[term]=[(i,idf*tf*2.5/(tf+norm[i])) for i,tf in rows]

    def rank(self, question):
        scores=[0.0]*self.n
        for term in sorted(set(tokens(question))):
            for i,weight in self.weights.get(term,()): scores[i]+=weight
        # Round before sorting to break floating-point near-ties deterministically.
        from heapq import nsmallest
        return nsmallest(K,range(self.n),key=lambda i:(-round(scores[i],12),i))


def references(raw_sets, source):
    """Each alternative is a sufficient set of exact spans; all spans within a set are required."""
    if not isinstance(raw_sets,list) or not raw_sets: raise ValueError('Missing sufficient evidence sets')
    output=[]
    for group in raw_sets:
        if not isinstance(group,list) or not group: raise ValueError('Empty evidence set')
        chars=set()
        for item in group:
            a,b,quote=(item[k] for k in ('start','end','quote'))
            if type(a) is not int or type(b) is not int or not 0<=a<b<=len(source) or source[a:b]!=quote:
                raise ValueError(f'Quote or offsets do not match the exact archived source: {a}:{b}')
            part={i for i in range(a,b) if not source[i].isspace()}
            if not part: raise ValueError('Empty reference evidence')
            chars.update(part)
        output.append(chars)
    return output


def complete(sets, spans):
    spans=tuple(spans)
    return any(all(any(a<=i<b for a,b in spans) for i in required) for required in sets)


def reviewed_input(path, panel, questions):
    from datetime import date
    raw=json.loads(path.read_text(encoding='utf-8'))
    if raw.get('dataset')!=DATASET or not isinstance(raw.get('decisions'),list): raise ValueError('Invalid review file or dataset')
    seen=set(); accepted={}; dispositions=Counter()
    for row in raw['decisions']:
        qid=row['question_id']; status=row['decision']
        if qid not in panel or qid in seen or status not in ('keep','rewrite','reject','uncertain'): raise ValueError(f'Invalid review decision for {qid}')
        seen.add(qid); dispositions[status]+=1
        identity=row.get('reviewer','').strip()
        if not identity or identity.lower() in ('ai','chatgpt','unknown','tbd','anonymous') or not row.get('reason','').strip(): raise ValueError(f'Missing reviewer or reason for {qid}')
        date.fromisoformat(row['review_date'])
        if status in ('reject','uncertain'): continue
        q=questions[qid]
        # Absence decisions are retained for accounting, but there is no positive-span metric.
        if not q['answerable']=='true': continue
        if row.get('sufficient_evidence_confirmed') is not True: raise ValueError(f'Sufficiency not confirmed for {qid}')
        if row.get('document_id')!=q['gold_document_id']: raise ValueError(f'Source version changed for {qid}; requires revised panel protocol')
        question=row.get('question','').strip(); answer=row.get('answer','').strip()
        if not question or not answer or status=='keep' and question!=q['question']: raise ValueError(f'Invalid reviewed question or answer: {qid}')
        accepted[qid]=dict(question=question, sets=row['evidence_sets'])
    dispositions['pending']=len(panel-seen)
    if not accepted: raise ValueError('No accepted answerable rows with confirmed evidence; do not report a verified result')
    return accepted,dict(dispositions)


def paired(rows):
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows: grouped[r['family_id']][r['question_id']].append(r)
    family=[]
    for qs in grouped.values():
        a=statistics.mean(statistics.mean(r['no_heading_hit'] for r in g) for g in qs.values())
        b=statistics.mean(statistics.mean(r['heading_hit'] for r in g) for g in qs.values())
        family.append((a,b,b-a))
    return grouped,family


def aggregate(label, rows):
    if not rows: raise ValueError(f'No eligible observations: {label}')
    byfamily, samples=paired(rows); values=[x[2] for x in samples]; bounds=[None,None]
    if len(samples)>1:
        rng=random.Random(19004)
        boot=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(4000)); bounds=[100*boot[99],100*boot[3899]]
    return dict(analysis=label,questions=len({r['question_id'] for r in rows}),families=len(byfamily),observations=len(rows),seeds=len({r['condition_id'] for r in rows}),no_heading_pct=100*statistics.mean(a for a,_,_ in samples),heading_pct=100*statistics.mean(b for _,b,_ in samples),delta_pp=100*statistics.mean(values),ci_low_pp=bounds[0],ci_high_pp=bounds[1],improved=sum(r['heading_hit']>r['no_heading_hit'] for r in rows),worse=sum(r['heading_hit']<r['no_heading_hit'] for r in rows),tied=sum(r['heading_hit']==r['no_heading_hit'] for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--reviewed',type=Path); p.add_argument('--out',type=Path,default=DEFAULT); args=p.parse_args()
    if args.reviewed and (args.out.resolve()==DEFAULT.resolve() or args.out.exists()): p.error('--reviewed requires a new output directory; do not overwrite the pilot')
    qs={r['question_id']:r for r in read_csv(FROZEN/'data/questions.csv') if r['split']=='evaluation'}
    panel_rows=read_csv(PANEL); panel={r['question_id'] for r in panel_rows}
    assert len(panel_rows)==len(panel)==63 and panel<=qs.keys()
    ev={r['question_id']:r for r in read_csv(FROZEN/'data/evidence.csv')}
    if args.reviewed:
        chosen,dispositions=reviewed_input(args.reviewed,panel,qs)
    else:
        chosen={qid:dict(question=qs[qid]['question'],sets=[[dict(start=int(ev[qid]['source_start']),end=int(ev[qid]['source_end']),quote=ev[qid]['exact_quote'])]]) for qid in sorted(panel) if qs[qid]['answerable']=='true'}
        assert len(chosen)==31
        dispositions={'pending':len(panel)}
    evidence={}
    for qid,item in chosen.items():
        q=qs[qid]; doc=q['gold_document_id']; source=(FROZEN/'data/text_clean'/f'{doc}.txt').read_text(encoding='utf-8')
        evidence[qid]=(doc,paragraphs(doc,source),references(item['sets'],source))
    rows=[]; parents={}; saved={}
    if not args.reviewed and RUN.is_file():
        with RUN.open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)
                if r['question_id'] in chosen and r['condition_id'] in CONDS and r['answerer']=='extractive' and r['retriever']=='bm25':
                    saved[r['question_id'],r['condition_id']]=r['metrics']['strict_source_reference_span_hit_at5']
        assert len(saved)==len(chosen)*len(CONDS)
    for cond in CONDS:
        folder=INDEX/cond; cp=folder/'chunks.jsonl'; dp=folder/'damage.json'
        chunks=list(map(json.loads,cp.read_text(encoding='utf-8').splitlines())); damage=json.loads(dp.read_text()); parents[cond]={'chunks':len(chunks),'chunks_sha256':digest(cp),'damage_sha256':digest(dp)}
        assert len(chunks)==len({c['chunk_id'] for c in chunks})
        models=[BM25(chunks,key) for key in (without_heading,lambda c:c['indexed_text'])]
        for qid,item in sorted(chosen.items()):
            q=qs[qid]; doc,paras,sets=evidence[qid]; removed=set(damage[doc]['removed_paragraph_ids']); retained=complete(sets,((p['source_start'],p['source_end']) for p in paras if p['paragraph_id'] not in removed))
            ranked=[[chunks[i] for i in model.rank(item['question'])] for model in models]
            hits=[complete(sets,(span for c in team if c['document_id']==doc for span in c['source_spans'])) for team in ranked]
            if any(hits) and not retained: raise ValueError(f'Hit when evidence was deleted: {qid} {cond}')
            if saved and hits[1]!=saved[qid,cond]: raise ValueError(f'Could not replicate archived heading outcome for {qid} {cond}')
            status=lambda hit:'source_incomplete' if not retained else 'hit' if hit else 'survived_but_missed'
            rows.append(dict(question_id=qid,family_id=q['family_id'],document_id=doc,condition_id=cond,source_retained=int(retained),no_heading_hit=int(hits[0]),heading_hit=int(hits[1]),no_heading_state=status(hits[0]),heading_state=status(hits[1]),no_heading_top5=';'.join(c['chunk_id'] for c in ranked[0]),heading_top5=';'.join(c['chunk_id'] for c in ranked[1])))
    clean=[r for r in rows if r['condition_id']=='clean']; damaged=[r for r in rows if r['condition_id']!='clean']; survive=[r for r in damaged if r['source_retained']]
    always={r['question_id'] for r in damaged}-{r['question_id'] for r in damaged if not r['source_retained']}
    # The secondary estimate is conditional on survival, so the set can change across seeds.
    summary=[aggregate('primary_clean',clean),aggregate('secondary_deletion_all',damaged)]
    if survive: summary.append(aggregate('secondary_deletion_survived',survive))
    if always: summary.append(aggregate('sensitivity_deletion_always_survived',[r for r in damaged if r['question_id'] in always]))
    stages=[dict(condition=label,arm=arm,**{state:sum(r[f'{arm}_state']==state for r in group) for state in ('source_incomplete','survived_but_missed','hit')},observations=len(group)) for label,group in [('clean',clean),('deletion_three_seeds',damaged)] for arm in ('no_heading','heading')]
    pivots=[]
    for qid in sorted(chosen):
        g=[r for r in rows if r['question_id']==qid]; c=g[0]
        pivots.append(dict(question_id=qid,document_id=c['document_id'],clean_outcome='improved' if c['heading_hit']>c['no_heading_hit'] else 'worse' if c['heading_hit']<c['no_heading_hit'] else 'same',clean_no_heading=c['no_heading_hit'],clean_heading=c['heading_hit'],damaged_seeds_survived=sum(r['source_retained'] for r in g[1:]),damaged_seeds_improved=sum(r['heading_hit']>r['no_heading_hit'] for r in g[1:]),damaged_seeds_worse=sum(r['heading_hit']<r['no_heading_hit'] for r in g[1:])))
    args.out.mkdir(parents=True,exist_ok=True)
    if args.reviewed:
        # Preserve the exact review input and evaluated queries in the new local run only.
        write_json(args.out/'review_input.json',json.loads(args.reviewed.read_text(encoding='utf-8')))
    write_csv(args.out/'paired_rows.csv',rows); write_csv(args.out/'summary.csv',summary); write_csv(args.out/'first_loss_counts.csv',stages); write_csv(args.out/'question_changes.csv',pivots)
    write_json(args.out/'manifest.json',dict(status='reviewer_supplied_reference_run' if args.reviewed else 'draft_pilot_not_human_validated',dataset=DATASET,reviewed_input_sha256=digest(args.reviewed) if args.reviewed else None,panel_sha256=digest(PANEL),dispositions=dispositions,k=K,primary='clean: equal-family paired hit@5 delta, heading minus no-heading',secondary='50% paragraph deletion, seed averages within question, conditional and unconditional',archived_heading_hits_matched=len(saved),conditions=parents,output_sha256={f:digest(args.out/f) for f in ('paired_rows.csv','summary.csv','first_loss_counts.csv','question_changes.csv')},method='Fixed archived chunks and queries. Remove only the injected heading line for the control. Fit standard BM25 corpus statistics separately per arm. Corpus order breaks score ties after rounding to 12 decimals. Span hits require all non-whitespace coordinates in any one sufficient evidence set. Bootstrap families, not rows.',generation_run=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
