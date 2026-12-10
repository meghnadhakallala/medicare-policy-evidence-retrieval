# Version-scoped retrieval: exploratory research record

This package contains a reanalysis-ready subset of a thesis study on locating evidence in archived US Medicare Local Coverage Determinations. A question supplies the exact policy number and version. The primary comparison holds BM25 weights and indexed passages fixed while restricting the scoped arm to that record. This software is for research, not a coverage or clinical decision.

## Findings and interpretation

On 24 answerable draft questions, complete annotated-reference hit@5 was 18/24 corpus-wide and 19/24 scoped. Across 30 questions and six warm repetitions per arm, pooled median retrieval time was 3.96 vs 1.17 ms; p95 was 4.39 vs 1.63 ms on the recorded single-thread ARM CPU environment. Of 150 returned passages per arm, 53 vs 0 belonged to another exact record; the scoped zero is enforced by the filter. None of the 53 was a different version of the same LCD number. The question panel had been previously inspected and labels remain pending independent review; these results are exploratory and do not show human time saved or answer accuracy.

## Recompute the saved-result audit

The included standard-library audit verifies the chunk and panel hashes, maps saved passage IDs to document versions, recomputes leakage and warm timing summaries, and writes a new output directory. It does **not** rerun inference or establish reference-label sufficiency.

```bash
python3 scripts/audit_scoped_leakage.py --out results/recomputed-audit
python3 -m unittest discover -s tests
```

Inputs: `studies/qa_optimization/review/medicare_panel_30_draft.csv`, `studies/qa_optimization/runs/scoped-retrieval-01/`, and `studies/expanded_v2/indexes/expanded-provisional-fe19c6a5228f/clean/chunks.jsonl`. The archived clean policy texts are under `studies/expanded_v2/data/freezes/expanded-provisional-fe19c6a5228f/studies/expanded_v2/data/text_clean/`. Existing findings and provenance are in `studies/qa_optimization/runs/leakage-audit-01/`. The internal manifest captures original input and code hashes.

## Full experiment rerun: additional assets required

The full runner is provided for inspection, but this package intentionally omits the MiniLM weights, the 13 MB passage-embedding matrix, the FLAN generator, and the original CMS source ZIP. Therefore `scripts/run_scoped_retrieval.py` will **not** run until the exact local embedding checkpoint and `clean/embeddings.npy` have been restored and hashes checked against the run manifest. It also needs compatible NumPy, PyTorch and sentence-transformers; see the original `requirements-lock.txt` and `models/manifest.json`. Hardware and load affect latency, so new timings are separate measurements, not guaranteed reproductions of the saved numbers. The CMS archive source notes and 131 clean derivative texts are included for provenance. Confirm third-party redistribution rights and institutional rules before publishing this package.

## Review status

See `docs/EVIDENCE_AND_REVISION_AUDIT.md`, `docs/REFERENCE_AUDIT.md`, and `studies/qa_optimization/review/INDEPENDENT_REFERENCE_REVIEW.md`. The latter explains why exact source matching is not an independent adequacy review. Any future evaluation needs a fresh held-out panel and thresholds fixed before its outputs are examined. No raw patient data, credentials, confidential university assignment brief, uploaded cover image, or model weights are deliberately included. Review the files and your own Git history for sensitive content before making any repository public.

## Figures and presentations

`figures/FIGURE_INDEX.csv` indexes the 46 figures used in the polished review draft, with SVG files where available. `slides/` contains three editable narrative presentations (overview, methods/results and defence) plus an all-figures companion. They are research-review drafts; the source panel and reference labels remain provisional. Check all figure and third-party rights before public distribution.

The complete original thesis, editable Word export and user-provided cover are deliberately **not** included: check copyright, institutional submission rules, and permission for cover distribution separately. No licence for this project code or authored materials has been established; all rights are reserved unless the author explicitly chooses one. References to third-party source and model materials are not a grant of rights.
