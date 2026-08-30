"""
医学知识库（Milvus）

功能：
1. 文档向量化和存储
2. 语义检索
3. 知识库管理

参考实现：/Users/saintgeo/Desktop/self-learn/shanglv
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger

from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

from .bm25_index import BM25Index


class MedicalKnowledgeBase:
    """医学知识库"""

    _instance = None

    def __new__(cls, *args, **kwargs):
        """实现单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        db_path: str = "./knowledge/data/milvus_lite_local.db",
        collection_name: str = "medical_knowledge",
        embedding_model: str = "BAAI/bge-small-zh-v1.5"
    ):
        """
        初始化医学知识库

        Args:
            db_path: Milvus Lite 数据库文件路径
            collection_name: Collection 名称
            embedding_model: Embedding 模型名称或本地路径
        """
        # 防止重复初始化
        if hasattr(self, '_initialized'):
            return

        self.db_path = db_path
        self.collection_name = collection_name
        self._bm25_index = None

        # 确保数据目录存在
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # 初始化 Embedding 模型（支持本地路径）
        # 优先检查本地缓存路径
        local_model_path = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-small-zh-v1.5" / "snapshots"

        if local_model_path.exists():
            # 找到最新的 snapshot
            snapshots = sorted(local_model_path.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if snapshots:
                model_path = str(snapshots[0])
                logger.info(f"Loading embedding model from local cache: {model_path}")
                self.embedding_model = SentenceTransformer(model_path, device='cpu')
            else:
                logger.info(f"Loading embedding model: {embedding_model}")
                self.embedding_model = SentenceTransformer(embedding_model, device='cpu')
        else:
            logger.info(f"Loading embedding model: {embedding_model}")
            self.embedding_model = SentenceTransformer(embedding_model, device='cpu')

        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded (dimension={self.embedding_dim})")

        # 初始化 Milvus Lite
        logger.info(f"Connecting to Milvus Lite: {db_path}")
        self.milvus_client = MilvusClient(db_path)

        # 创建 collection（如果不存在）
        if not self.milvus_client.has_collection(collection_name):
            logger.info(f"Creating collection: {collection_name}")
            self.milvus_client.create_collection(
                collection_name=collection_name,
                dimension=self.embedding_dim,
                metric_type="COSINE",  # 余弦相似度
                auto_id=True  # 自动生成整数ID
            )
        else:
            logger.info(f"Collection already exists: {collection_name}")

        self._load_collection()
        self._initialized = True

    def _load_collection(self):
        """Ensure the collection is loaded before search."""
        try:
            state = self.milvus_client.get_load_state(self.collection_name)
            if state.get("state") != "Loaded":
                logger.info(f"Loading collection: {self.collection_name}")
                self.milvus_client.load_collection(self.collection_name)
        except Exception as e:
            logger.warning(f"Failed to load collection {self.collection_name}: {e}")

    def _chunk_text(self, text: str, chunk_size: int = 1024, overlap: int = 100) -> List[str]:
        """
        分块文本

        Args:
            text: 原始文本
            chunk_size: 块大小（字符数）
            overlap: 重叠字符数

        Returns:
            文本块列表
        """
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap  # 重叠

        return chunks

    def add_documents(self, documents: List[Dict[str, Any]], chunk_size: int = 1024) -> int:
        """
        添加文档到知识库（支持分块）

        Args:
            documents: 文档列表，每个文档包含 id, content, metadata
            chunk_size: 分块大小（字符数），默认 1024

        Returns:
            成功添加的文档块数量
        """
        if not documents:
            logger.warning("No documents to add")
            return 0

        logger.info(f"Adding {len(documents)} documents to knowledge base (chunk_size={chunk_size})...")

        # 分块并向量化
        all_chunks = []
        for doc in documents:
            chunks = self._chunk_text(doc["content"], chunk_size=chunk_size)
            for i, chunk in enumerate(chunks):
                metadata = doc.get("metadata", {}).copy()
                metadata["doc_id"] = doc["id"]
                metadata["chunk_id"] = i
                metadata["total_chunks"] = len(chunks)

                all_chunks.append({
                    "content": chunk,
                    "metadata": metadata
                })

        logger.info(f"Split into {len(all_chunks)} chunks")

        # 向量化
        contents = [chunk["content"] for chunk in all_chunks]
        vectors = self.embedding_model.encode(contents, show_progress_bar=True)

        # 准备数据
        data = []
        for i, chunk in enumerate(all_chunks):
            data.append({
                "vector": vectors[i].tolist(),
                "content": chunk["content"],
                "metadata": json.dumps(chunk["metadata"], ensure_ascii=False)
            })

        # 插入
        self.milvus_client.insert(self.collection_name, data)
        self._bm25_index = None
        logger.info(f"Successfully added {len(data)} chunks")

        return len(data)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        检索相关文档

        Args:
            query: 查询文本
            top_k: 返回top K个结果
            filter_type: 可选的类型过滤（如 "lifestyle", "disease_classification"）

        Returns:
            文档列表，每个文档包含 id, content, metadata, score
        """
        logger.debug(f"Searching for: {query} (top_k={top_k}, filter_type={filter_type})")

        # 向量化查询
        query_vector = self.embedding_model.encode([query])[0]

        # 构建过滤条件
        filter_expr = None
        if filter_type:
            filter_expr = f'metadata like "%\\"type\\": \\"{filter_type}\\"%"'

        # 检索
        try:
            try:
                results = self.milvus_client.search(
                    collection_name=self.collection_name,
                    data=[query_vector.tolist()],
                    limit=top_k,
                    filter=filter_expr,
                    output_fields=["content", "metadata"]
                )
            except Exception as e:
                if "call load() before search" not in str(e):
                    raise
                logger.warning("Collection released before search; loading and retrying")
                self._load_collection()
                results = self.milvus_client.search(
                    collection_name=self.collection_name,
                    data=[query_vector.tolist()],
                    limit=top_k,
                    filter=filter_expr,
                    output_fields=["content", "metadata"]
                )
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

        # 格式化结果
        documents = []
        for hits in results:
            for hit in hits:
                try:
                    documents.append({
                        "id": hit["id"],
                        "content": hit["entity"]["content"],
                        "metadata": json.loads(hit["entity"]["metadata"]),
                        "score": 1 - hit["distance"]  # 转换为相似度分数
                    })
                except Exception as e:
                    logger.warning(f"Failed to parse result: {e}")
                    continue

        logger.debug(f"Found {len(documents)} documents")
        return documents

    def hybrid_search(
        self,
        query: str,
        top_k: int = 3,
        filter_type: Optional[str] = None,
        vector_top_k: Optional[int] = None,
        bm25_top_k: Optional[int] = None,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search using vector recall + BM25 recall + RRF fusion.

        The current knowledge base is lightweight, so the default recall size is
        intentionally modest: at least 6 candidates per path and at most 10.
        """
        recall_k = min(max(top_k * 2, 6), 10)
        vector_top_k = vector_top_k or recall_k
        bm25_top_k = bm25_top_k or recall_k

        vector_results = []
        bm25_results = []

        try:
            vector_results = self.search(
                query=query,
                top_k=vector_top_k,
                filter_type=filter_type
            )
        except Exception as e:
            logger.warning(f"Vector search failed during hybrid search: {e}")

        try:
            bm25_results = self._get_bm25_index().search(
                query=query,
                top_k=bm25_top_k,
                filter_type=filter_type
            )
        except Exception as e:
            logger.warning(f"BM25 search failed during hybrid search: {e}")

        if not vector_results and not bm25_results:
            return []
        if not bm25_results:
            return vector_results[:top_k]
        if not vector_results:
            return bm25_results[:top_k]

        fused = self._rrf_fuse(vector_results, bm25_results, rrf_k=rrf_k)
        logger.debug(
            f"Hybrid search returned {len(fused[:top_k])} docs "
            f"(vector={len(vector_results)}, bm25={len(bm25_results)}, filter={filter_type})"
        )
        return fused[:top_k]

    def _get_bm25_index(self) -> BM25Index:
        """Lazily build a BM25 index over the local txt knowledge documents."""
        if self._bm25_index is None:
            doc_dir = Path(__file__).parent / "data" / "documents"
            self._bm25_index = BM25Index.from_documents_directory(doc_dir)
        return self._bm25_index

    def bm25_search(
        self,
        query: str,
        top_k: int = 5,
        filter_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Expose the lexical retrieval path for evaluation and diagnostics."""
        return self._get_bm25_index().search(
            query=query,
            top_k=top_k,
            filter_type=filter_type,
        )

    @staticmethod
    def _result_key(doc: Dict[str, Any]) -> str:
        metadata = doc.get("metadata", {})
        doc_id = metadata.get("doc_id") or metadata.get("filename") or str(doc.get("id", ""))
        chunk_id = metadata.get("chunk_id", 0)
        return f"{doc_id}:{chunk_id}"

    def _rrf_fuse(
        self,
        vector_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        fused: Dict[str, Dict[str, Any]] = {}

        def add_results(results: List[Dict[str, Any]], source: str):
            for rank, doc in enumerate(results, start=1):
                key = self._result_key(doc)
                if key not in fused:
                    item = dict(doc)
                    item["metadata"] = dict(doc.get("metadata", {}))
                    item["retrieval_sources"] = []
                    item["hybrid_score"] = 0.0
                    item["vector_score"] = 0.0
                    item["bm25_score"] = 0.0
                    fused[key] = item

                item = fused[key]
                item["hybrid_score"] += 1.0 / (rrf_k + rank)
                if source not in item["retrieval_sources"]:
                    item["retrieval_sources"].append(source)
                if source == "vector":
                    item["vector_score"] = max(item["vector_score"], float(doc.get("score", 0.0)))
                elif source == "bm25":
                    item["bm25_score"] = max(item["bm25_score"], float(doc.get("score", 0.0)))

        add_results(vector_results, "vector")
        add_results(bm25_results, "bm25")

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                item["hybrid_score"],
                item["vector_score"],
                item["bm25_score"],
            ),
            reverse=True
        )

        for item in ranked:
            item["score"] = max(item["vector_score"], item["bm25_score"] * 0.85)

        return ranked

    def delete_collection(self):
        """删除 collection（用于测试）"""
        if self.milvus_client.has_collection(self.collection_name):
            self.milvus_client.drop_collection(self.collection_name)
            self._bm25_index = None
            logger.info(f"Deleted collection: {self.collection_name}")

    def count_documents(self) -> int:
        """统计文档数量"""
        try:
            stats = self.milvus_client.describe_collection(self.collection_name)
            # Note: Milvus Lite may not return accurate count, this is a best-effort
            return stats.get("num_entities", 0)
        except Exception as e:
            logger.warning(f"Failed to count documents: {e}")
            return 0
