"""Hybrid Chinese RAG retriever: zh_bigram BM25 + FAISS vector + RRF + optional Multi-Query."""

from __future__ import annotations

import pathlib
from typing import Iterable, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


def zh_bigram(text: str) -> list[str]:
    """Tokenize Chinese/mixed text into overlapping 2-char bigrams for BM25."""
    cleaned = "".join(text.lower().split())
    if not cleaned:
        return []
    if len(cleaned) == 1:
        return [cleaned]
    return [cleaned[i : i + 2] for i in range(len(cleaned) - 1)]


def table_to_markdown(rows: Sequence[Sequence[str | None]]) -> str:
    """Convert a 2D extracted table into Markdown format so column-value alignment is preserved."""
    cleaned = [
        [("" if cell is None else str(cell)).replace("\n", " ").strip() for cell in row]
        for row in rows
        if any(cell is not None and str(cell).strip() for cell in row)
    ]
    if not cleaned:
        return ""
    header = cleaned[0]
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in cleaned[1:]:
        padded = row + [""] * max(0, len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def _extract_pdf_text(path: pathlib.Path) -> str:
    try:
        import pdfplumber  # type: ignore
    except ImportError as exc:
        raise ImportError("解析 PDF 需要安装 pdfplumber: pip install pdfplumber") from exc

    parts: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            text = (page.extract_text() or "").strip()
            if text:
                parts.append(text)
            for table in page.extract_tables() or []:
                md = table_to_markdown(table)
                if md:
                    parts.append(md)
    return "\n\n".join(parts)


def _extract_docx_text(path: pathlib.Path) -> str:
    try:
        import docx  # type: ignore
    except ImportError as exc:
        raise ImportError("解析 Word 需要安装 python-docx: pip install python-docx") from exc

    doc = docx.Document(str(path))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        md = table_to_markdown(rows)
        if md:
            parts.append(md)
    return "\n\n".join(parts)


def load_and_split_docs(
    docs_dir: pathlib.Path | str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Load markdown, text, PDF, and Word documents and recursively split into overlapping chunks."""
    directory = pathlib.Path(docs_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {directory}")

    raw_docs: list[Document] = []
    for path in sorted(directory.glob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            content = path.read_text(encoding="utf-8").strip()
        elif suffix == ".pdf":
            content = _extract_pdf_text(path).strip()
        elif suffix == ".docx":
            content = _extract_docx_text(path).strip()
        else:
            continue
        if content:
            raw_docs.append(Document(page_content=content, metadata={"source": path.name}))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source', 'doc')}#{idx}"
    return chunks


def rrf_fuse(
    ranked_lists: Sequence[Sequence[Document]],
    weights: Sequence[float] | None = None,
    k: int = 60,
    top_k: int = 5,
) -> list[Document]:
    """Reciprocal Rank Fusion (RRF) across multiple retriever rankings."""
    if not ranked_lists:
        return []
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    for retriever_idx, docs in enumerate(ranked_lists):
        weight = weights[retriever_idx] if retriever_idx < len(weights) else 1.0
        for rank, doc in enumerate(docs, start=1):
            key = doc.metadata.get("chunk_id") or doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [doc_map[key] for key, _ in ordered[:top_k]]


class HybridKnowledgeRetriever:
    """Combines zh_bigram BM25, optional FAISS dense retrieval, and Multi-Query."""

    def __init__(
        self,
        docs_dir: pathlib.Path | str,
        embeddings=None,
        llm=None,
        offline_bm25_only: bool = False,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> None:
        self.chunks = load_and_split_docs(
            docs_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.tokenized_corpus = [zh_bigram(doc.page_content) for doc in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.chunks else None
        self.embeddings = embeddings
        self.llm = llm
        self.offline_bm25_only = offline_bm25_only or embeddings is None
        self.vectorstore = None

        if not self.offline_bm25_only and self.chunks:
            from langchain_community.vectorstores import FAISS

            self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)

    def _bm25_search(self, query: str, top_k: int = 5) -> list[Document]:
        if not self.bm25 or not self.chunks:
            return []
        tokens = zh_bigram(query)
        scores = self.bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked_indices[:top_k]]

    def _vector_search(self, query: str, top_k: int = 5) -> list[Document]:
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search(query, k=top_k)

    def expand_queries(self, query: str, num_queries: int = 3) -> list[str]:
        """Generate multi-angle query rewrites via LLM when available."""
        if self.llm is None:
            return [query]
        prompt = (
            f"你是企业知识库检索助手。请针对以下问题生成 {num_queries} 个不同角度的中文检索问法，"
            "每行一条，不要编号和解释。\n\n原始问题："
            f"{query}"
        )
        try:
            resp = self.llm.invoke(prompt)
            content = getattr(resp, "content", str(resp))
            variants = [line.strip() for line in str(content).splitlines() if line.strip()]
            return [query] + variants[:num_queries]
        except Exception:
            return [query]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        use_multi_query: bool = False,
    ) -> list[Document]:
        """Retrieve relevant chunks in 'bm25', 'vector', or 'hybrid' mode."""
        queries: Iterable[str] = (
            self.expand_queries(query) if (use_multi_query and self.llm is not None) else [query]
        )

        ranked_lists: list[list[Document]] = []
        weights: list[float] = []
        for q in queries:
            if mode in {"bm25", "hybrid"}:
                ranked_lists.append(self._bm25_search(q, top_k=max(top_k, 5)))
                weights.append(0.4 if mode == "hybrid" else 1.0)
            if mode in {"vector", "hybrid"} and not self.offline_bm25_only:
                ranked_lists.append(self._vector_search(q, top_k=max(top_k, 5)))
                weights.append(0.6 if mode == "hybrid" else 1.0)

        if not ranked_lists:
            return []
        if len(ranked_lists) == 1:
            return ranked_lists[0][:top_k]
        return rrf_fuse(ranked_lists, weights=weights, k=60, top_k=top_k)
