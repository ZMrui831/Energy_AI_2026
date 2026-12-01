# -*- coding: utf-8 -*-
"""OpenAI-compatible 模型客户端。"""

from __future__ import annotations

from threading import RLock
from typing import Callable, TypedDict

from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

from ..config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, DEEPSEEK_TIMEOUT


class Message(TypedDict):
    role: str
    content: str


class LLMClientError(Exception):
    """LLM 调用失败。"""


class LLMClient:
    """支持同步与流式响应的 OpenAI-compatible 客户端。"""

    def __init__(
        self,
        api_key: str = LLM_API_KEY,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
        timeout: float = DEEPSEEK_TIMEOUT,
    ):
        self._lock = RLock()
        self.api_key = (api_key or '').strip()
        self.base_url = (base_url or 'https://api.deepseek.com').rstrip('/')
        self.model = (model or 'deepseek-v4-flash').strip()
        self.timeout = float(timeout)
        self._client: OpenAI | None = (
            OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
            if self.api_key
            else None
        )

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def model_name(self) -> str:
        return self.model

    def _request_kwargs(self, messages: list[dict[str, str]], stream: bool, max_tokens: int) -> dict[str, object]:
        kwargs: dict[str, object] = {
            'model': self.model,
            'messages': messages,
            'max_tokens': max_tokens,
            'stream': stream,
        }
        if 'deepseek' in self.base_url.lower():
            kwargs['extra_body'] = {'thinking': {'type': 'disabled'}}
        return kwargs

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 4096) -> str:
        if not self.configured or self._client is None:
            raise LLMClientError('LLM_API_KEY / DEEPSEEK_API_KEY 未配置。')
        try:
            with self._lock:
                client = self._client
                kwargs = self._request_kwargs(messages, stream=False, max_tokens=max_tokens)
            response = client.chat.completions.create(**kwargs)
        except AuthenticationError as exc:
            raise LLMClientError('LLM 鉴权失败，请检查 API Key 是否正确。') from exc
        except RateLimitError as exc:
            raise LLMClientError('LLM 请求过于频繁或额度不足，请稍后重试。') from exc
        except APIConnectionError as exc:
            raise LLMClientError('LLM 网络连接失败，请检查网络或代理设置。') from exc
        except APIError as exc:
            raise LLMClientError(f'LLM 接口返回异常: {exc}') from exc
        except Exception as exc:
            raise LLMClientError(f'调用 LLM 时出现未知错误: {exc}') from exc

        choices = getattr(response, 'choices', None)
        if not isinstance(choices, (list, tuple)) or not choices:
            raise LLMClientError('LLM 响应异常: choices 缺失或为空。')
        message = getattr(choices[0], 'message', None)
        content = getattr(message, 'content', None) if message is not None else None
        if content is None or not str(content).strip():
            raise LLMClientError('LLM 响应异常: assistant 内容为空。')
        return str(content).strip()

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        on_delta: Callable[[str], None] | None = None,
        max_tokens: int = 4096,
    ) -> str:
        """发送 messages；普通自然语言实时回调 on_delta，协议 JSON 静默聚合后交外层解析。"""
        if not self.configured or self._client is None:
            raise LLMClientError('LLM_API_KEY / DEEPSEEK_API_KEY 未配置。')
        chunks: list[str] = []
        should_emit: bool | None = None
        pending_prefix = ''
        try:
            with self._lock:
                client = self._client
                kwargs = self._request_kwargs(messages, stream=True, max_tokens=max_tokens)
            stream = client.chat.completions.create(**kwargs)
            for event in stream:
                if not getattr(event, 'choices', None):
                    continue
                delta = event.choices[0].delta
                content = getattr(delta, 'content', None)
                if content is None:
                    continue
                text = str(content)
                if not text:
                    continue
                chunks.append(text)
                if on_delta is None:
                    continue
                if should_emit is None:
                    pending_prefix += text
                    stripped = pending_prefix.lstrip()
                    if not stripped:
                        continue
                    # 首字符若为 '{' / '```json' / '<｜DSML｜' / '<｜｜DSML｜｜' 可能是工具协议信封，先静默聚合不流式透传到气泡
                    if len(stripped) < 16 and (
                        stripped.startswith(('<', '```')) and not stripped.startswith('<p') and 'DSML' not in stripped and 'json' not in stripped
                    ):
                        continue
                    should_emit = not (
                        stripped.startswith('{')
                        or stripped.startswith('```json')
                        or ('DSML' in stripped[:20] and stripped.startswith('<'))
                    )
                    if should_emit:
                        on_delta(pending_prefix)
                    pending_prefix = ''
                    continue
                if should_emit:
                    on_delta(text)
        except AuthenticationError as exc:
            raise LLMClientError('LLM 鉴权失败，请检查 API Key 是否正确。') from exc
        except RateLimitError as exc:
            raise LLMClientError('LLM 请求过于频繁或额度不足，请稍后重试。') from exc
        except APIConnectionError as exc:
            raise LLMClientError('LLM 网络连接失败，请检查网络或代理设置。') from exc
        except APIError as exc:
            raise LLMClientError(f'LLM 接口返回异常: {exc}') from exc
        except Exception as exc:
            raise LLMClientError(f'调用 LLM 时出现未知错误: {exc}') from exc

        content = ''.join(chunks).strip()
        if not content:
            raise LLMClientError('LLM 响应异常: assistant 内容为空。')
        return content
