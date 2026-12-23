"""
RAG 知识库 —— 基于 ChromaDB 的真实检索实现。

功能：
  1. 文档导入：将文本切片后存入 ChromaDB（自动生成 Embedding）
  2. 语义检索：根据 query 从知识库中检索最相关的文档片段
  3. 与 MCP 工具框架集成：作为 knowledge_search 工具的真实 handler

ChromaDB 在这里的角色：
  - memory/ 中用于存储对话记忆（情景记忆 + 用户画像）
  - 这里用于存储知识库文档（RAG 检索）
  两者是不同的 collection，互不干扰。
"""
import asyncio
import hashlib
import json
import logging
import os
import pathlib
from typing import Any, Dict, List, Optional

from core.chroma_embedding import collection_embedding_options


logger = logging.getLogger(__name__)

# 内置知识文档目录：data/knowledge/*.json，可用 ECHOMIND_KNOWLEDGE_DIR 覆盖。
DEFAULT_DOCS_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "knowledge"


class KnowledgeBase:
    """
    基于 ChromaDB 的 RAG 知识库。

    ChromaDB 内置了 Embedding 模型（all-MiniLM-L6-v2），
    调用 add() 时自动生成向量，query() 时自动做语义匹配。
    不需要额外调用 Anthropic Embeddings API。
    """

    COLLECTION_NAME = "knowledge_base"

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
        knowledge_dir: Optional[str] = None,
    ):
        import chromadb

        configured_dir = (knowledge_dir or os.getenv("ECHOMIND_KNOWLEDGE_DIR", "")).strip()
        self._docs_dir = pathlib.Path(configured_dir) if configured_dir else DEFAULT_DOCS_DIR

        # 优先连接独立 ChromaDB 服务（服务端内置 embedding 模型，客户端无需下载）
        self._use_server = False
        try:
            # HttpClient 默认也会初始化 ChromaDB telemetry；显式关闭避免 posthog 兼容性错误日志。
            self._client = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            self._client.heartbeat()
            self._use_server = True
            logger.info(f"知识库 ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception:
            logger.info(f"知识库 ChromaDB 服务不可用，使用本地模式: {chroma_path}")
            self._client = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        # 默认使用 ChromaDB 自带的 embedding，可显式切换到本机 Ollama。
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"description": "EchoMind RAG 知识库"},
            **collection_embedding_options(),
        )

        # 如果知识库为空，导入默认文档
        if self._collection.count() == 0:
            self._load_default_docs()

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        """
        批量导入文档到知识库。

        documents 格式: [{"title": "...", "content": "..."}, ...]
        长文档会自动切片（每片 500 字）。
        """
        ids, docs, metas = [], [], []
        seen_ids = set()

        for doc in documents:
            title   = doc.get("title", "")
            content = doc.get("content", "")
            chunks  = self._chunk_text(content, chunk_size=500)

            for i, chunk in enumerate(chunks):
                doc_id = hashlib.md5(f"{title}_{i}_{chunk[:50]}".encode()).hexdigest()
                if doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)
                ids.append(doc_id)
                docs.append(chunk)
                metadata = {"title": title, "chunk_index": i, "total_chunks": len(chunks)}
                if doc.get("source"):
                    # 保留文档来源，便于回答中追溯依据，也方便排查过期资料。
                    metadata["source"] = str(doc["source"])
                metas.append(metadata)

        if ids:
            # doc_id 由「标题+切片序号+片段前缀」确定，重复导入同一篇文档会命中已有 ID。
            # 这里必须用 upsert：add 会让 ChromaDB 抛 DuplicateError，整批导入一起失败。
            self._collection.upsert(ids=ids, documents=docs, metadatas=metas)
            logger.info(f"知识库导入 {len(ids)} 个文档片段")

        return len(ids)

    async def add_documents_async(self, documents: List[Dict[str, str]]) -> int:
        """异步导入文档；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.add_documents, documents)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        语义检索：根据 query 返回最相关的文档片段。

        ChromaDB 内部自动将 query 转为向量，与存储的文档向量做余弦相似度匹配。
        """
        results = self._collection.query(
            query_texts=[query],
            n_results=top_k,
        )

        items = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                items.append({
                    "title":    meta.get("title", ""),
                    "content":  doc,
                    "score":    round(1.0 - dist, 4),  # ChromaDB 返回距离，转为相似度
                    "chunk":    meta.get("chunk_index", 0),
                })

        return items

    async def search_async(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """异步检索；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.search, query, top_k)

    @property
    def doc_count(self) -> int:
        return self._collection.count()

    async def doc_count_async(self) -> int:
        """异步获取文档片段数量。"""
        return await asyncio.to_thread(self._collection.count)

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict]:
        """
        作为 MCP 工具的 handler 注册。

        MCPToolManager.register(Tool(
            name="knowledge_search",
            handler=kb.search_handler,
            ...
        ))
        """
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        return await self.search_async(query, top_k=top_k)

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """将长文本按 chunk_size 切片，保留语义完整性（按句号/换行切分）。"""
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        chunks = []
        current = ""
        # 按句子切分
        sentences = text.replace("\n", "。").split("。")
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            # 没有句号的长段落也必须遵守切片长度上限。
            if len(sent) > chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                while len(sent) > chunk_size:
                    chunks.append(sent[:chunk_size])
                    sent = sent[chunk_size:]
            if len(current) + len(sent) + 1 > chunk_size:
                if current:
                    chunks.append(current)
                current = sent
            else:
                current = f"{current}。{sent}" if current else sent

        if current:
            chunks.append(current)

        return chunks

    def _load_default_docs(self) -> None:
        """从 data/knowledge/*.json 导入内置客服业务文档。"""
        documents = self._read_default_docs()
        if not documents:
            logger.warning("未找到内置知识文档，跳过默认导入: %s", self._docs_dir)
            return
        self.add_documents(documents)
        logger.info("已导入默认知识库: %d 篇文档（%s）", len(documents), self._docs_dir)

    def _read_default_docs(self) -> List[Dict[str, str]]:
        """读取知识目录下的 JSON 文档，单个文件支持对象或对象数组。"""
        if not self._docs_dir.is_dir():
            return []

        documents: List[Dict[str, str]] = []
        for path in sorted(self._docs_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as ex:
                logger.warning("读取知识文档失败 %s: %s", path.name, ex)
                continue

            items = payload if isinstance(payload, list) else [payload]
            for item in items:
                if not isinstance(item, dict):
                    logger.warning("跳过格式不正确的知识文档: %s", path.name)
                    continue
                title = str(item.get("title", "")).strip()
                content = str(item.get("content", "")).strip()
                if not title or not content:
                    logger.warning("跳过缺少 title/content 的知识文档: %s", path.name)
                    continue
                document = {"title": title, "content": content}
                if item.get("source"):
                    document["source"] = str(item["source"])
                documents.append(document)
        return documents
