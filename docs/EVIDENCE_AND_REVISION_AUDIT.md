# Evidence audit and revision plan

## Evidence checked before revision

| Item | Evidence | Status |
|---|---|---|
| Primary manuscript | Downloads DOCX hash matches v20 appendix DOCX: `adef8cce9cfdc3db858fecf26ed20380951c8c6beb97a5277e11a346f2d7b123`. | Matched |
| Visual reference | Downloads reader PDF hash matches the uploaded PDF. Used for design, not as the source of the study. | Matched |
| Data and scope | Scope-run manifest: 131 records, 9,069 passages, 30 questions across 25 families; 24 answerable questions across 24 families. | Saved artifact; draft labels |
| Complete reference hit@5 | 18/24 corpus-wide and 19/24 scoped; one gain, no losses. Multiple passages can jointly cover the reference. | Saved rankings, exploratory |
| Warm retrieval | Pooled median 3.96 vs 1.17 ms; p95 4.39 vs 1.63 ms, 180 observations per arm. Median paired per-question difference −2.76 ms; 30/30 faster in this run. | Recomputed from timings; one single-thread CPU setting |
| Cross-record retrieval | 53/150 vs 0/150 returned passages outside the exact named record; 20/30 global questions contain at least one. None has the same LCD number with a different version. | Recomputed by `scripts/audit_scoped_leakage.py`; zero scoped is enforced by filter |
| Label status | Draft rows are `approved_metadata_pending`; quoted coordinates and file hashes can be checked, but do not establish clinical or semantic sufficiency. | `[VERIFY]` independent reference review |
| Output interpretation | Existing answer generation, degradation and heading-ablation analyses use other settings and/or cohorts. | Historical/supporting, not pooled into the primary comparison |
| Missing metrics | No validated single-passage targets, MRR, measured throughput, cold-query timing, peak memory, or prospective constrained optimization threshold. | Not claimed; future work |

## Revised research design

**Question:** When the exact LCD number and version are supplied in a question, how does restricting BM25 to that record affect complete annotated evidence coverage, retrieval latency, and the share of top-five passages from other records, compared with corpus-wide BM25?

**Leading title:** Optimising Version-Scoped BM25 Retrieval for Medicare Coverage Policies: A Paired Evaluation of Evidence Coverage, Latency, and Cross-Record Retrieval.

Shorter options: (1) *Version-Scoped BM25 for Medicare Policy Search*; (2) *Faster Search of Named Medicare Policy Versions*; (3) *Evidence Retrieval from Versioned Medicare Policies*. “Faster” describes this measured run, not all deployments.

Objectives are to preserve and describe the archived corpus and labels; implement a paired filter comparison; score complete reference coverage and exact-record retrieval; measure paired warm CPU latency; and assess limitations and practical implications. The expected latency reduction and possible hit improvement are exploratory expectations, not preregistered tests. A prospective constrained objective—minimise p95 subject to a stakeholder-approved minimum hit rate and acceptable leakage—is a future decision rule; no threshold was set for this inspected panel.

Chapter flow follows the reader template: system architecture and introduction; methods and measurement; ethical considerations; literature; implementation; findings and discussion; conclusion; bibliography and appendices. The reader PDF retains the declaration in Appendix F.

## Figure and table plan

| Exhibit | Source / purpose |
|---|---|
| Architecture, paired-condition diagram, cohort flow | Manifest, input panel, and implemented `run_scoped_retrieval.py`; show known identifier and post-ranking audit. |
| Coverage and paired gains/losses | `rankings.csv` and `leakage-audit-01/paired_questions.csv`, 24 positive questions. |
| Paired latency | Six-repeat per-question medians in `leakage-audit-01/paired_questions.csv`; pooled p95 separately reported from 180 timings/arm. |
| Cross-record retrieval | `leakage-audit-01/summary.csv`; 150 returned passages/arm, split exact record vs outside. |
| Speed–coverage plot | Descriptive comparison of two saved BM25 configurations; not an optimization frontier or threshold analysis. |
| Main result table | Saved scope `summary.csv`; includes secondary MiniLM and rank fusion, clearly not primary outcomes. |
| Parameter sensitivity, throughput, single-passage MRR | Not included: no verified sweep, throughput workload, or validated single-passage labels. |

## Next work, in priority order

1. `[VERIFY]` Independently review each reference span, sufficiency, named version, and acceptable alternatives; save signed decisions and separate a new family-held-out panel before seeing its outputs.
2. Before evaluating that panel, agree minimum acceptable complete hit@5 and outside-record rate. If actual single-passage labels are verified, implement Hit@5 and truncated MRR@k as separate metrics; do not relabel the existing multi-span hit.
3. Plan paired family-aware uncertainty intervals and, if assumptions are defensible, a paired binary test. One discordant item here is not a robust basis for broad inference. Keep existing results exploratory.
4. Measure throughput under a specified workload, startup and cold-query latency with appropriate boundaries, and peak memory if those claims are needed. Do not equate retrieval milliseconds with staff time saved.
5. For actual workflow claims, propose a supervised user task with completion time, correct-version rate and task success, subject to necessary approvals. This has not been run.
6. Complete claim-level bibliography verification, resolve `[VERIFY]` items, confirm the official declaration location and word-count rules, and verify any cover art rights.

## Consistency check

The revised abstract, research question, method, table, leakage figure and conclusion use the same denominators and scope. No MRR, parameter optimization, clinical efficacy or human time-saving claim is made. The title uses cross-record retrieval rather than suggesting observed same-LCD version leakage. The truthful assistance declaration is unchanged. The reader-style cover is a vector placeholder because image generation was unavailable; the requested realistic image remains outstanding.
