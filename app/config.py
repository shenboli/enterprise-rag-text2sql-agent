"""Configuration loader using environment variables."""

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass

from dotenv import load_dotenv

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    api_key: str = os.getenv("DASHSCOPE_API_KEY", "")
    base_url: str = os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    llm_model: str = os.getenv("LLM_MODEL", "qwen-plus")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")
    demo_db_path: pathlib.Path = ROOT_DIR / os.getenv("DEMO_DB_PATH", "data/demo_business.db")
    docs_dir: pathlib.Path = ROOT_DIR / os.getenv("DOCS_DIR", "data/sample_docs")

    @property
    def has_llm_key(self) -> bool:
        return bool(self.api_key and self.api_key != "your_api_key_here")


settings = Settings()
