"""Heading-aware passages with reversible original character-span mapping."""
from __future__ import annotations
import re
from common import digest

EXCLUDED = {"Bibliography", "CMS revision-history entries"}

def paragraphs(document_id, text):
    section = None
    output=[]
    for match in re.finditer(r"\S[^\n]*(?:\n(?!\s*\n)[^\n]+)*", text):
        body=match.group()
        if body.startswith("## "):
            first,_,rest=body.partition("\n")
            section=first[3:].strip()
            if not rest.strip():
                continue
            start=match.start()+len(first)+1
            body=rest
        else:
            start=match.start()
        if section is None or section in EXCLUDED or body.startswith("### "):
            continue
        end=start+len(body)
        output.append({"paragraph_id":f"{document_id}:p{start}","section":section,
                       "source_start":start,"source_end":end,"clean_text":body,"text":body})
    return output

def make_chunks(document, para_rows, tokenizer, max_tokens=96, overlap=24):
    if not 0 <= overlap < max_tokens:
        raise ValueError("Overlap must be smaller than passage length")
    output=[]
    for section in dict.fromkeys(p["section"] for p in para_rows):
        selected=[p for p in para_rows if p["section"]==section and p["text"]]
        combined=""
        mapping=[]
        for p in selected:
            if combined:
                combined+="\n\n"
            start=len(combined)
            combined+=p["text"]
            assert len(p["text"])==len(p["clean_text"])
            mapping.append((start,len(combined),p))
        offsets=tokenizer(combined,add_special_tokens=False,return_offsets_mapping=True,verbose=False)["offset_mapping"]
        for token_start in range(0,len(offsets),max_tokens-overlap):
            window=offsets[token_start:token_start+max_tokens]
            if not window:
                continue
            left,right=window[0][0],window[-1][1]
            spans=[]
            para_ids=[]
            for a,b,p in mapping:
                lo,hi=max(left,a),min(right,b)
                if hi>lo:
                    spans.append([p["source_start"]+lo-a,p["source_start"]+hi-a])
                    para_ids.append(p["paragraph_id"])
            body=combined[left:right]
            indexed=f"{document['title']}\n{section}\n{body}"
            if len(tokenizer(indexed,add_special_tokens=True)["input_ids"])>256:
                raise ValueError("Encoder input exceeds 256 tokens including metadata")
            output.append({"chunk_id":f"{document['document_id']}:{digest([section,spans,body])[:16]}",
                           "document_id":document["document_id"],"section":section,"text":body,
                           "indexed_text":indexed,"source_spans":spans,"paragraph_ids":para_ids})
            if token_start+max_tokens>=len(offsets):
                break
    return output
