# Reference audit — v21 review edition

This audit verifies identity and accessibility of sources, not every proposition made about them. The current manuscript contains `[VERIFY]` to prevent treating the bibliography as a completed claim-level review.

## Checked against primary or official source pages

| Source | Check | Stable location |
|---|---|---|
| BEIR, Thakur et al. | Authors, title, year and heterogeneous retrieval benchmark checked on arXiv abstract. | https://arxiv.org/abs/2104.08663 |
| Sentence-BERT, Reimers and Gurevych | Authors, title, year and cosine-comparable sentence embeddings checked on arXiv. | https://arxiv.org/abs/1908.10084 |
| RRF, Cormack, Clarke and Büttcher | Paper and rank-fusion formula with damping constant checked in full paper; the thesis scope run uses top 20 candidates, not the historical top 60. | https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf |
| CMS Medicare Coverage Database | Official search page verified. The exact archived export and its selection remain locally identified by checksum, not a claim that the current live database matches it. | https://www.cms.gov/medicare-coverage-database/search.aspx |
| RAG, RGB, DPR, Fusion-in-Decoder, T5, FLAN, Lost in the Middle, SQuAD 2.0, ALCE, Self-RAG, CRAG, RAGAS, ARES | Title and author identity checked against the arXiv abstract pages cited in the thesis. This is not a full-text verification of every claim or of venue metadata. | Individual arXiv links are retained in the bibliography. |
| FLAN-T5-small and all-MiniLM-L6-v2 | Model card titles verified; local checkpoint revisions are recorded in the experiment manifest. | https://huggingface.co/google/flan-t5-small and https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |
| Zipf | Book identity checked in the NLM catalogue. It does not by itself prove how users behave in this study. | https://www.ncbi.nlm.nih.gov/nlmcatalog/274664 |

## Unresolved checks

- `[VERIFY]` Check every retained citation's specific claim and publication/venue metadata against the complete original, not only the abstract. Some inherited case-study interpretations require full-text review.
- The CMS archive digest matches the local `data/raw/SOURCE_NOTES.md` and `studies/expanded_v2/data/build_manifest.json`. The notes record retrieval on 30 October 2026 and a 29 October Last-Modified date. This is corroboration by the local project record, not an independent CMS timestamp; the current live page is not the archived snapshot.
- A BM25 background article was checked against the IR Anthology record: Robertson and Zaragoza (2009), volume 3(4), pages 333–389, https://doi.org/10.1561/1500000019. Its Crossref response disagrees on volume/pages, and the publisher page was blocked. The citation has not been added; reconcile using an authoritative publication copy before doing so.
- `[VERIFY]` Confirm the institution's required citation style and whether preprint years or final publication years should be shown.
