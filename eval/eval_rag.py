"""Evaluate Hit@5 retrieval performance across BM25, Vector, and Hybrid RRF modes."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.rag.retriever import HybridKnowledgeRetriever


def evaluate(mode: str = "bm25", use_multi_query: bool = False, top_k: int = 5) -> float:
    qa_path = ROOT / "eval" / "sample_qa.json"
    dataset = json.loads(qa_path.read_text(encoding="utf-8"))

    embeddings = None
    llm = None
    if mode in {"vector", "hybrid"} and settings.has_llm_key:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.api_key,
            base_url=settings.base_url,
            check_embedding_ctx_length=False,
        )
        if use_multi_query:
            llm = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.api_key,
                base_url=settings.base_url,
            )

    retriever = HybridKnowledgeRetriever(
        docs_dir=ROOT / "data" / "sample_docs",
        embeddings=embeddings,
        llm=llm,
        offline_bm25_only=(embeddings is None),
    )

    hits = 0
    for item in dataset:
        docs = retriever.retrieve(
            item["question"],
            top_k=top_k,
            mode="bm25" if embeddings is None else mode,
            use_multi_query=use_multi_query,
        )
        matched = any(
            d.metadata.get("source") == item["expected_source"]
            and item["expected_keyword"] in d.page_content
            for d in docs
        )
        if matched:
            hits += 1

    hit_rate = hits / len(dataset) if dataset else 0.0
    print(f"Mode={mode} | MultiQuery={use_multi_query} | Hit@{top_k}: {hits}/{len(dataset)} ({hit_rate:.1%})")
    return hit_rate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG Hit@5 accuracy")
    parser.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="bm25")
    parser.add_argument("--multi-query", action="store_true")
    args = parser.parse_args()
    evaluate(mode=args.mode, use_multi_query=args.multi_query)
