---
name: disease-code
description: Search for ICD-10 disease codes and classifications. Use when user asks about disease coding, classification, or needs ICD-10 codes for medical records.
---

# Disease Code (疾病编码)

查询 ICD-10 疾病编码和分类信息。

## 底层实现

- 技术: 混合检索（Milvus 向量检索 + BM25 + RRF）
- 类型过滤: `disease_classification`
