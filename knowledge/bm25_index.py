"""
Lightweight BM25 index for local medical documents.

The project knowledge base is small, so this implementation keeps the index
in memory and avoids extra runtime dependencies.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger


LATIN_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> List[str]:
    """
    Tokenize mixed Chinese/English medical text for BM25.

    English, numbers, and medical codes are kept as word tokens. Chinese spans
    are represented by char unigrams plus 2-4 grams, which works well for the
    current small knowledge base without requiring jieba.
    """
    text = (text or "").lower()
    tokens: List[str] = []

    for match in LATIN_TOKEN_RE.finditer(text):
        token = match.group(0)
        tokens.append(token)
        if "-" in token or "_" in token:
            tokens.extend(part for part in re.split(r"[-_]", token) if part)

    for match in CJK_RE.finditer(text):
        span = match.group(0)
        tokens.extend(span)
        for n in (2, 3, 4):
            if len(span) >= n:
                tokens.extend(span[i:i + n] for i in range(len(span) - n + 1))

    return tokens


class BM25Index:
    """In-memory BM25 index over the same txt documents used by Milvus."""

    def __init__(self, documents: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(doc["content"]) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths else 0.0
        )
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        self.idf = self._build_idf()

        logger.info(f"BM25 index initialized with {len(self.documents)} chunks")

    @classmethod
    def from_documents_directory(
        cls,
        doc_dir: Path,
        chunk_size: int = 1024,
        overlap: int = 100,
    ) -> "BM25Index":
        documents = []
        for txt_file in sorted(doc_dir.glob("*.txt")):
            content = txt_file.read_text(encoding="utf-8")
            metadata = cls._metadata_from_filename(txt_file, content)
            chunks = cls._chunk_text(content, chunk_size=chunk_size, overlap=overlap)

            doc_id = f"{metadata['type']}_{txt_file.stem}"
            for chunk_id, chunk in enumerate(chunks):
                chunk_metadata = dict(metadata)
                chunk_metadata.update({
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "total_chunks": len(chunks),
                })
                documents.append({
                    "id": f"{doc_id}:{chunk_id}",
                    "content": chunk,
                    "metadata": chunk_metadata,
                })

        return cls(documents)

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 1024, overlap: int = 100) -> List[str]:
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - overlap
        return chunks

    @staticmethod
    def _metadata_from_filename(txt_file: Path, content: str) -> Dict[str, Any]:
        filename = txt_file.stem
        parts = filename.split("_", 2)
        file_num = parts[0] if parts else "99"
        disease_name = parts[2] if len(parts) > 2 else ""

        try:
            numeric_prefix = int(file_num)
        except ValueError:
            numeric_prefix = 99

        if numeric_prefix < 10:
            doc_type = "lifestyle"
            source = "生活方式建议数据库"
        elif 10 <= numeric_prefix < 20:
            doc_type = "disease_classification"
            source = "ICD-10疾病编码数据库"
        elif 20 <= numeric_prefix < 30:
            doc_type = "clinical_guideline"
            source = "临床指南数据库"
        else:
            doc_type = "general"
            source = "医学知识库"

        if not disease_name:
            disease_name = content.split("\n", 1)[0].strip()

        return {
            "type": doc_type,
            "disease": disease_name,
            "source": source,
            "filename": txt_file.name,
        }

    def _build_idf(self) -> Dict[str, float]:
        doc_count = len(self.doc_tokens)
        document_frequency: Counter[str] = Counter()

        for tokens in self.doc_tokens:
            document_frequency.update(set(tokens))

        return {
            term: math.log(1 + (doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_terms = Counter(query_tokens)
        scored: List[Dict[str, Any]] = []

        for idx, doc in enumerate(self.documents):
            metadata = doc.get("metadata", {})
            if filter_type and metadata.get("type") != filter_type:
                continue

            score = self._score_document(idx, query_terms)
            if score <= 0:
                continue

            scored.append({
                "id": doc["id"],
                "content": doc["content"],
                "metadata": metadata,
                "bm25_raw_score": score,
            })

        scored.sort(key=lambda item: item["bm25_raw_score"], reverse=True)
        top_results = scored[:top_k]

        if top_results:
            max_score = top_results[0]["bm25_raw_score"] or 1.0
            for item in top_results:
                item["score"] = item["bm25_raw_score"] / max_score

        return top_results

    def _score_document(self, doc_index: int, query_terms: Counter[str]) -> float:
        frequencies = self.term_frequencies[doc_index]
        doc_length = self.doc_lengths[doc_index] or 1
        score = 0.0

        for term, query_count in query_terms.items():
            term_frequency = frequencies.get(term, 0)
            if term_frequency == 0:
                continue

            idf = self.idf.get(term, 0.0)
            numerator = term_frequency * (self.k1 + 1)
            denominator = term_frequency + self.k1 * (
                1 - self.b + self.b * doc_length / (self.avg_doc_length or 1)
            )
            score += idf * numerator / denominator * query_count

        return score
