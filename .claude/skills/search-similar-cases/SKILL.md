---
name: search-similar-cases
description: Search similar historical cases from long-term memory (Mem0). Use when user asks "有类似的案例吗", "之前有人问过", "相关病例", or when context from past sessions would be helpful.
---

# Search Similar Cases (搜索相似案例)

搜索 Mem0 长期记忆中的相似历史案例。

## When to Use

- 用户问"有类似的案例吗""之前有人问过这个问题吗"
- 用户明确需要自己过去会话中的病史、用药或事件
- 当前会话摘要和最近对话无法覆盖所需信息

## 调用方式

```bash
/search-similar-cases 高血压患者的饮食建议
```

## 返回格式

```json
{
  "answer": "格式化的相似案例",
  "total_found": 3,
  "query": "高血压患者的饮食建议"
}
```

## Note

This skill searches the current user's **cross-session memory** using Mem0. Do not call it when current-session history already covers the request. Pass the current session ID when available so the active conversation can be excluded.
