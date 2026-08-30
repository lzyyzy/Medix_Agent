# Memory Effect Evaluation

## Rolling Summary Compression

- Comparison: full visible conversation history vs rolling summary plus the latest three turns.
- Archived-fact micro recall: 76.0%
- Case-average fact recall: 77.8%
- State consistency: 3/3
- Average full-history context character reduction: 49.5%
- Compaction success: 5/7
- Summary-attempt latency: 4.141s average, 7.461s max (7 attempts)

| Case | Turns | Full chars | Injected chars | Reduction | Fact recall | Missing facts |
|---|---:|---:|---:|---:|---:|---|
| summary_20_turns | 20 | 3149 | 2051 | 34.9% | 100.0% | - |
| summary_35_turns | 35 | 5591 | 1989 | 64.4% | 50.0% | hba1c, metformin_stopped, hypoglycemia_negative, bmi |
| summary_50_turns | 50 | 7930 | 4033 | 49.1% | 83.3% | inhaler_frequency, obstetric_followup |

## Long-Term Retrieval

- Fixture write success: 8/8
- Positive-query Top-1 / Top-3 hit rate: 100.0% / 100.0%
- Positive-query relevant-session macro Recall@3: 94.7%
- Top-3 hit rate after successful fixture writes: 100.0%
- Positive-query MRR@3: 1.000
- Unsupported-history rejection rate: 0.0%
- End-to-end lookup accuracy: 84.6%

| Query | Expected session | First expected rank | Relevant Recall@3 | Result |
|---|---|---:|---:|---:|
| ltm_q01 | ltm-htn-2024 | 1 | 100.0% | PASS |
| ltm_q02 | ltm-allergy-penicillin | 1 | 100.0% | PASS |
| ltm_q03 | ltm-kidney-checkup | 1 | 100.0% | PASS |
| ltm_q04 | ltm-surgery-appendix | 1 | 100.0% | PASS |
| ltm_q05 | ltm-asthma-inhaler | 1 | 100.0% | PASS |
| ltm_q06 | ltm-pregnancy-followup | 1 | 100.0% | PASS |
| ltm_q07 | ltm-diabetes-2023 | 1 | 100.0% | PASS |
| ltm_q08 | ltm-family-history | 1 | 100.0% | PASS |
| ltm_q09 | no matching history | - | - | FAIL |
| ltm_q10 | no matching history | - | - | FAIL |
| ltm_q11 | ltm-htn-2024, ltm-diabetes-2023, ltm-asthma-inhaler, ltm-family-history | 1 | 75.0% | PASS |
| ltm_q12 | ltm-pregnancy-followup, ltm-asthma-inhaler, ltm-allergy-penicillin | 1 | 66.7% | PASS |
| ltm_q13 | ltm-diabetes-2023, ltm-kidney-checkup | 1 | 100.0% | PASS |

## Interpretation Boundaries

- Compression reduction compares against injecting the entire visible history; it is not a tokenizer-specific token count.
- Long-term retrieval uses a random, isolated Mem0 user. Negative-query rejection reveals that retrieval alone cannot verify unsupported personal facts; the answer layer still needs evidence and abstention checks.
- The datasets are lightweight regression sets with intentionally difficult state-update and unsupported-history cases, not public medical benchmarks.
