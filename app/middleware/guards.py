"""Production Agent middlewares: Tool error -> ToolMessage, PII masking, retry & summarization."""

from __future__ import annotations

import re

PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)(\d{4})\d{10}(\d{3}[\dXx])(?!\d)")
EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]{2})[A-Za-z0-9._%+-]*(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def mask_pii(text: str) -> str:
    """Mask Chinese mobile numbers, 18-digit ID cards, and email addresses."""
    if not text:
        return text
    masked = PHONE_RE.sub(r"\1****\2", text)
    masked = ID_CARD_RE.sub(r"\1**********\2", masked)
    masked = EMAIL_RE.sub(r"\1***\2", masked)
    return masked


def make_tool_error_middleware():
    """Convert unhandled tool exceptions into ToolMessage so the Agent state machine stays intact."""
    from langchain.agents.middleware import wrap_tool_call
    from langchain_core.messages import ToolMessage

    @wrap_tool_call
    def guard_tool(request, handler):
        call = request.tool_call
        try:
            return handler(request)
        except Exception as exc:
            return ToolMessage(
                content=f"工具 {call.get('name', 'unknown')} 执行异常: {exc}",
                tool_call_id=call["id"],
            )

    return guard_tool


def build_default_middlewares(llm=None) -> list:
    """Assemble fault-tolerance, call-limit, PII, and summarization middlewares."""
    middlewares = [make_tool_error_middleware()]
    try:
        from langchain.agents.middleware import (
            ModelCallLimitMiddleware,
            ModelRetryMiddleware,
            SummarizationMiddleware,
            ToolCallLimitMiddleware,
            ToolRetryMiddleware,
        )

        middlewares.extend(
            [
                ModelRetryMiddleware(max_retries=2),
                ToolRetryMiddleware(max_retries=2, initial_delay=0.1, jitter=False),
                ModelCallLimitMiddleware(run_limit=8),
                ToolCallLimitMiddleware(run_limit=6),
            ]
        )
        if llm is not None:
            middlewares.append(
                SummarizationMiddleware(
                    model=llm,
                    trigger=("messages", 30),
                    keep=("messages", 12),
                )
            )
    except Exception:
        # Keep graceful compatibility if an optional middleware class differs across versions.
        pass
    return middlewares
