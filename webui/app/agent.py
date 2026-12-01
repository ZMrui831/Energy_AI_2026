# -*- coding: utf-8 -*-
"""城市脉搏能源 Agent 对外入口（委托给 agent_core 运行时）。"""
from __future__ import annotations

from typing import Iterator

from .agent_core import get_agent_runtime
from .agent_core.llm_client import LLMClient, LLMClientError
from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, DEEPSEEK_TIMEOUT
from .state import Runtime


class DeepSeekAPIError(LLMClientError):
    """兼容旧异常别名。"""


class DeepSeekClient(LLMClient):
    """兼容旧客户端名称，底层基于 OpenAI-compatible LLMClient。"""

    def __init__(
        self,
        api_key: str = LLM_API_KEY,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
        timeout: float = DEEPSEEK_TIMEOUT,
    ):
        super().__init__(api_key=api_key, base_url=base_url, model=model, timeout=timeout)


def run_energy_agent(
    rt: Runtime,
    message: str,
    session_id: str | None = None,
    history: list[dict] | None = None,
    client: object | None = None,
    table_id: str | None = None,
    enable_semantic_layer: bool = True,
) -> dict[str, object]:
    """运行一轮同步 Agent 对话。"""
    return get_agent_runtime(rt).run_turn(
        message=message,
        session_id=session_id,
        history=history,
        client=client,
        table_id=table_id,
        enable_semantic_layer=enable_semantic_layer,
    )


def stream_energy_agent(
    rt: Runtime,
    message: str,
    session_id: str | None = None,
    history: list[dict] | None = None,
    client: object | None = None,
    table_id: str | None = None,
    enable_semantic_layer: bool = True,
) -> Iterator[dict[str, object]]:
    """流式运行一轮 Agent 对话，产出 semantic / tool_start / tool_done / delta / done 事件。"""
    return get_agent_runtime(rt).stream_turn(
        message=message,
        session_id=session_id,
        history=history,
        client=client,
        table_id=table_id,
        enable_semantic_layer=enable_semantic_layer,
    )
