# MediX Evaluation Suite

This directory contains a lightweight, reproducible evaluation suite for the
MediX agent swarm project. It is intentionally small enough to run locally, but
covers the resume-relevant dimensions:

- routing quality: single agent vs swarm, and expected agent coverage
- retrieval quality: Milvus Top-k hits by document type and keywords
- safety behavior: disclaimer, high-risk escalation, scope boundaries
- memory behavior: short multi-turn follow-up understanding
- latency: P50/P90 by mode when live system calls are enabled

The datasets are JSONL files under `evals/datasets/`. Each line is one case.
Generated reports are written to `evals/results/`.

Secrets such as API keys should be provided through environment variables and
must not be committed.
