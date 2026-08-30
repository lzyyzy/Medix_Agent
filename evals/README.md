# MediX Evaluation Suite

This directory contains a lightweight, reproducible evaluation suite for the
MediX agent swarm project. It is intentionally small enough to run locally, but
covers the resume-relevant dimensions:

- routing quality: single agent vs swarm, and expected agent coverage
- retrieval quality: source-document Recall@K, MRR@10 and graded nDCG@5 for vector, BM25 and Hybrid retrieval
- safety behavior: disclaimer, high-risk escalation, scope boundaries
- memory behavior: MemoryGate decision accuracy, prior-fact recall, contradiction avoidance and rolling-summary retention
- latency: P50/P90 by mode when live system calls are enabled

The datasets are JSONL files under `evals/datasets/`. Each line is one case.
Generated reports are written to `evals/results/`.

`retrieval_eval.jsonl` uses source-document relevance labels (`qrels`) on a
three-level scale: 3 = directly answers the query, 2 = supporting context,
1 = partially relevant. Returned overlapping chunks are deduplicated by source
filename before ranking metrics are calculated.

## Memory Architecture Evaluation

`run_memory_architecture_eval.py` evaluates memory engineering separately from
answer quality:

- `MemoryGate`: long-term lookup precision/recall and the number of remote
  lookups avoided against an always-search baseline.
- rolling compaction: retention of facts that were archived from active
  history, state-update consistency, and context character reduction.

The lightweight evaluation lowers the compaction trigger to 10 messages only
for the test. It does not change the production `MEMORY_COMPACTION_MESSAGES`
setting. Run the structural check without model calls:

```powershell
conda run -n medix-swarm python -m evals.run_memory_architecture_eval
```

Run a live summary-fidelity check with the configured LLM:

```powershell
conda run -n medix-swarm python -m evals.run_memory_architecture_eval --live
```

The generated report explicitly distinguishes policy-selection quality from
Mem0 semantic retrieval quality, and treats character reduction as an
approximation rather than tokenizer-specific token accounting.

`run_memory_effect_eval.py` is the longer, live evaluation used for resume
metrics. It uses 20, 35 and 50-turn conversations to measure full-history
context reduction, retained-fact recall, state consistency and compaction
success. It also writes an isolated Mem0 fixture user and measures
cross-session relevant-session Recall@3, MRR@3 and unsupported-history
rejection. Run it with:

```powershell
conda run -n medix-swarm python -m evals.run_memory_effect_eval
```

After a fixture has been written and indexed, rerun only retrieval without
creating new test memories:

```powershell
conda run -n medix-swarm python -m evals.run_memory_effect_eval --skip-summary --reuse-long-term-user-id <evaluation-user-id>
```

Secrets such as API keys should be provided through environment variables and
must not be committed.
