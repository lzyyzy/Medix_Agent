---
name: clinical-guideline
description: Search clinical practice guidelines and expert consensus documents. Use when user needs authoritative treatment standards or evidence-based medical recommendations.
---

# Clinical Guideline (临床指南)

检索临床诊疗指南和专家共识，获取权威的治疗标准。

## 底层实现

- 技术: 混合检索（Milvus 向量检索 + BM25 + RRF）
- 类型过滤: `clinical_guideline`
