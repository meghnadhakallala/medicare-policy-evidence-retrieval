"""Recompute leakage and paired warm summaries from immutable scope-run rankings."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'studies/qa_optimization/runs/scoped-retrieval-01'
PANEL=ROOT/'studies/qa_optimization/review/medicare_panel_30_draft.csv'
CHUNKS=ROOT/'studies/expanded_v2/indexes/expanded-provisional-fe19c6a5228f/clean/chunks.jsonl'
ARMS=('bm25_global','bm25_scoped')


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def unique(rows,key):
    result={key(r):r for r in rows}
    if len(result)!=len(rows):raise ValueError('Duplicate ID')
    return result

def leakage(doc, returned):
    stem=doc.rsplit('-v',1)[0]
    return {'outside_exact':sum(x!=doc for x in returned),
            'same_lcd_other_version':sum(x!=doc and x.rsplit('-v',1)[0]==stem for x in returned),
            'other_lcd':sum(x.rsplit('-v',1)[0]!=stem for x in returned)}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    manifest=json.loads((RUN/'manifest.json').read_text())
    for p,k in [(PANEL,'panel_sha256'),(CHUNKS,'chunks_sha256')]:
        if digest(p)!=manifest[k]:raise ValueError(f'Source hash differs from run: {p}')
    panel=unique(read(PANEL),lambda r:r['question_id'])
    chunks=unique([json.loads(l) for l in CHUNKS.open()],lambda r:r['chunk_id'])
    rankings=unique([r for r in read(RUN/'rankings.csv') if r['arm'] in ARMS],lambda r:(r['question_id'],r['arm']))
    if set(rankings)!={(q,a) for q in panel for a in ARMS}:raise ValueError('Unexpected ranking coverage')
    times=defaultdict(list)
    for r in read(RUN/'timings.csv'):
        if r['arm'] in ARMS: times[r['question_id'],r['arm']].append((int(r['repeat']),float(r['retrieval_ms'])))
    rows=[]
    for (qid,arm),r in sorted(rankings.items()):
        ids=r['chunk_ids'].split(';'); retrieved=[chunks[c]['document_id'] for c in ids]
        if len(ids)!=5 or len(set(ids))!=5:raise ValueError(f'Unexpected top five: {qid}')
        vals=times[qid,arm]
        if sorted(x[0] for x in vals)!=list(range(1,7)):raise ValueError(f'Missing repeat: {qid}')
        d=leakage(panel[qid]['document_id'],retrieved)
        if arm=='bm25_scoped' and d['outside_exact']:raise ValueError('Scope violation')
        rows.append(dict(question_id=qid,family_id=panel[qid]['family_id'],answerable=panel[qid]['answerable'],
                         arm=arm,reference_hit=r['hit'],returned=len(ids),**d,
                         warm_median_ms=median(v for _,v in vals)))
    summary=[]
    for arm in ARMS:
        rr=[r for r in rows if r['arm']==arm]; flat=[v for q in panel for _,v in times[q,arm]]
        summary.append(dict(arm=arm,questions=len(rr),returned=sum(r['returned'] for r in rr),
            outside_exact=sum(r['outside_exact'] for r in rr),queries_with_outside=sum(r['outside_exact']>0 for r in rr),
            same_lcd_other_version=sum(r['same_lcd_other_version'] for r in rr),other_lcd=sum(r['other_lcd'] for r in rr),
            hits=sum(r['reference_hit']=='1' for r in rr),positive_questions=sum(r['answerable']=='true' for r in rr),
            warm_observations=len(flat),warm_median_ms=median(flat),warm_p95_ms=quantiles(flat,n=100,method='inclusive')[94]))
    by={(r['question_id'],r['arm']):r for r in rows}; pairs=[]
    for q,r in panel.items():
        a,b=(by[q,x] for x in ARMS)
        pairs.append(dict(question_id=q,family_id=r['family_id'],answerable=r['answerable'],
                          global_hit=a['reference_hit'],scoped_hit=b['reference_hit'],
                          global_median_ms=a['warm_median_ms'],scoped_median_ms=b['warm_median_ms'],
                          delta_ms=b['warm_median_ms']-a['warm_median_ms'],
                          global_outside=a['outside_exact'],scoped_outside=b['outside_exact']))
    args.out.mkdir(parents=True,exist_ok=False)
    for name,data in [('per_arm.csv',rows),('summary.csv',summary),('paired_questions.csv',pairs)]:
        with (args.out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    info=dict(status='exploratory_reanalysis_of_inspected_panel',identity='exact document_id: LCD number and version',
        corpus_sha256=digest(CHUNKS),panel_sha256=digest(PANEL),rankings_sha256=digest(RUN/'rankings.csv'),
        timings_sha256=digest(RUN/'timings.csv'),script_sha256=digest(Path(__file__)),
        median_paired_delta_ms=median(r['delta_ms'] for r in pairs),queries_faster=sum(r['delta_ms']<0 for r in pairs),
        note='Different LCD IDs are outside-record results, not proof of another version of the same LCD. Scoped zero follows from filter.')
    (args.out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({'summary':summary,**info},indent=2))

if __name__=='__main__':main()
