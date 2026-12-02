"""FastAPI application exposing /health, /api/chat, /api/chat/stream (SSE), and Web UI."""

from __future__ import annotations

import asyncio
import json
import pathlib
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent import EnterpriseAssistantService
from app.config import settings

WEB_INDEX = pathlib.Path(__file__).resolve().parent.parent / "web" / "index.html"

app = FastAPI(title="Enterprise RAG & Text2SQL Agent", version="0.1.0")
_service: EnterpriseAssistantService | None = None


def get_service() -> EnterpriseAssistantService:
    global _service
    if _service is None:
        _service = EnterpriseAssistantService()
    return _service


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    thread_id: str = Field(default="demo-thread", max_length=128)


@app.get("/", response_class=HTMLResponse)
def index():
    if WEB_INDEX.is_file():
        return HTML_INDEX_RESPONSE()
    return HTMLResponse("<h1>Enterprise RAG & Text2SQL Agent</h1>")


def HTML_INDEX_RESPONSE() -> HTMLResponse:
    return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_configured": settings.has_llm_key,
        "docs_dir": str(settings.docs_dir),
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    return get_service().ask(req.query, thread_id=req.thread_id)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """SSE endpoint streaming tool state events and assistant tokens."""
    service = get_service()

    async def event_generator() -> AsyncGenerator[str, None]:
        yield (
            "event: status\n"
            f"data: {json.dumps({'stage': '检索与规划中...'}, ensure_ascii=False)}\n\n"
        )
        if await request.is_disconnected():
            return

        result = await asyncio.to_thread(service.ask, req.query, req.thread_id)
        for ev in result.get("tool_events", []):
            if await request.is_disconnected():
                return
            yield f"event: tool\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"

        text = str(result.get("answer", ""))
        for i in range(0, len(text), 12):
            if await request.is_disconnected():
                return
            chunk = text[i : i + 12]
            yield f"event: token\ndata: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.02)

        yield f"event: done\ndata: {json.dumps({'mode': result.get('mode')}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
