"""LiteLLM provider implementation for multi-provider support."""

import os
from typing import Any

import litellm
from litellm import acompletion
from loguru import logger

from nestorbot.providers.base import LLMProvider, LLMResponse, ToolCallRequest


class LiteLLMProvider(LLMProvider):
    """
    LLM provider using LiteLLM for multi-provider support.

    Supports OpenRouter, Anthropic, OpenAI, Gemini, and many other providers through
    a unified interface.
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_key_1: str | None = None,
        api_base: str | None = None,
        api_base_1: str | None = None,
        proxy: str | None = None,
        proxy_1: str | None = None,
        default_model: str = "gemini/gemini-3-flash-preview",
        small_model: str = "zai-org/GLM-4.5-Air",  # Default SiliconFlow model
        embedding_model: str = "Qwen/Qwen3-Embedding-0.6B",  # Default SiliconFlow embedding
        extra_headers: dict[str, str] | None = None,
    ):
        super().__init__(api_key, api_base)
        self.api_key_1 = api_key_1
        self.api_base_1 = api_base_1
        self.proxy = proxy
        self.proxy_1 = proxy_1
        self.default_model = default_model
        self.small_model = small_model
        self.embedding_model = embedding_model
        self.extra_headers = extra_headers or {}

        # Detect OpenRouter by api_key prefix or explicit api_base
        self.is_openrouter = (api_key and api_key.startswith("sk-or-")) or (
            api_base and "openrouter" in api_base
        )

        # Detect AiHubMix by api_base
        self.is_aihubmix = bool(api_base and "aihubmix" in api_base)

        # Track if using custom endpoint (vLLM, etc.)
        self.is_vllm = (
            bool(api_base) and not self.is_openrouter and not self.is_aihubmix
        )

        # Configure LiteLLM based on provider
        if api_key:
            if self.is_openrouter:
                # OpenRouter mode - set key
                os.environ["OPENROUTER_API_KEY"] = api_key
            elif self.is_aihubmix:
                # AiHubMix gateway - OpenAI-compatible
                os.environ["OPENAI_API_KEY"] = api_key
            elif self.is_vllm:
                # vLLM/custom endpoint - uses OpenAI-compatible API
                os.environ["HOSTED_VLLM_API_KEY"] = api_key
            # Other provider specific env vars should be set by the caller (CLI)
            # based on the full config, not just the default provider's key.

        if api_base:
            litellm.api_base = api_base

        # Disable LiteLLM logging noise
        litellm.suppress_debug_info = True

    async def get_embedding(self, text: str) -> list[float]:
        """
        Generate embedding for text using the configured embedding model.
        """
        text = text.replace("\n", " ")

        # Extract model name without provider prefix
        model = self.embedding_model.split("/")[-1] if "/" in self.embedding_model else self.embedding_model
        # Use openai/ prefix for OpenAI-compatible endpoints
        model = f"openai/{model}"

        kwargs = {
            "api_base": self.api_base_1,
            "api_key": self.api_key_1,
            "model": model,
            "input": [text],
        }
        if self.proxy_1:
            kwargs["proxy_url"] = self.proxy_1

        try:
            response = await litellm.aembedding(**kwargs)
            return response.data[0]["embedding"]
        except Exception as e:
            # Fallback/Error logging with full context
            logger.error(
                "Embedding request failed",
                extra={
                    "model": self.embedding_model,
                    "api_base_1": self.api_base_1,
                    "proxy_1": self.proxy_1,
                    "error_type": type(e).__name__,
                    "error": str(e),
                },
            )
            logger.exception("Embedding failed with exception")
            raise

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """
        Send a chat completion request via LiteLLM.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool definitions in OpenAI format.
            model: Model identifier (e.g., 'anthropic/claude-sonnet-4-5').
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.

        Returns:
            LLMResponse with content and/or tool calls.
        """
        model = model or self.default_model

        # Auto-prefix model names for known providers
        # (keywords, target_prefix, skip_if_starts_with)
        _prefix_rules = [
            (
                ("glm", "zhipu"),
                "zai",
                ("zhipu/", "zai/", "openrouter/", "hosted_vllm/"),
            ),
            (("qwen", "dashscope"), "dashscope", ("dashscope/", "openrouter/")),
            (("moonshot", "kimi"), "moonshot", ("moonshot/", "openrouter/")),
            (("gemini",), "gemini", ("gemini/",)),
        ]
        model_lower = model.lower()
        for keywords, prefix, skip in _prefix_rules:
            if any(kw in model_lower for kw in keywords) and not any(
                model.startswith(s) for s in skip
            ):
                model = f"{prefix}/{model}"
                break

        # Gateway/endpoint-specific prefixes (detected by api_base/api_key, not model name)
        # Only apply these if we are strictly using the 'default' provider loop
        # which might be OpenRouter or custom endpoint.
        # If we are routing to 'gemini/...' explicitly, we skip this.

        is_generic_provider = not any(
            model.startswith(p) for p in ["gemini/", "anthropic/", "deepseek/", "zai/"]
        )

        if is_generic_provider:
            if self.is_openrouter and not model.startswith("openrouter/"):
                model = f"openrouter/{model}"
            elif self.is_aihubmix:
                model = f"openai/{model.split('/')[-1]}"
            elif self.is_vllm and not model.startswith("hosted_vllm/"):
                model = f"hosted_vllm/{model}"

        # kimi-k2.5 only supports temperature=1.0
        if "kimi-k2.5" in model.lower():
            temperature = 1.0

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        # Handle Proxy injection
        if self.proxy:
            kwargs["proxy_url"] = self.proxy

        # Handle API Base/Header injection relative to specific providers if needed
        # But mostly we rely on Env Vars now.
        if self.api_base and is_generic_provider:
            kwargs["api_base"] = self.api_base

        if self.extra_headers:
            kwargs["extra_headers"] = self.extra_headers

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            response = await acompletion(**kwargs)
            return self._parse_response(response)
        except Exception as e:
            # Return error as content for graceful handling
            return LLMResponse(
                content=f"Error calling LLM: {str(e)}",
                finish_reason="error",
            )

    def _parse_response(self, response: Any) -> LLMResponse:
        """Parse LiteLLM response into our standard format."""
        choice = response.choices[0]
        message = choice.message

        tool_calls = []
        if hasattr(message, "tool_calls") and message.tool_calls:
            for tc in message.tool_calls:
                # Parse arguments from JSON string if needed
                args = tc.function.arguments
                if isinstance(args, str):
                    import json

                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}

                tool_calls.append(
                    ToolCallRequest(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args,
                    )
                )

        usage = {}
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            usage=usage,
        )

    async def chat_small_model(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """
        Specialized chat method for lightweight tasks (Boundary Detection, Episode Gen).
        Uses the configured small_model with the secondary provider (api_key_1 / api_base_1).

        This is intentionally independent from self.chat() to avoid parameter conflicts,
        since chat() is designed for the agent loop (with tools, provider auto-detection, etc.).
        """
        # Extract model name without provider prefix, use openai/ prefix for OpenAI-compatible APIs
        model = self.small_model.split("/")[-1] if "/" in self.small_model else self.small_model
        if self.api_base_1 and "bigmodel.cn" in self.api_base_1:
            model = f"openai/{model}"

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if self.proxy_1:
            kwargs["proxy_url"] = self.proxy_1
        if self.api_base_1:
            kwargs["api_base"] = self.api_base_1
        if self.api_key_1:
            kwargs["api_key"] = self.api_key_1

        try:
            response = await acompletion(**kwargs)
            return self._parse_response(response)
        except Exception as e:
            # 打印详细的小模型调用上下文，方便排查 Connection error 之类的问题
            logger.error(
                "Error calling small model via LiteLLMProvider.chat_small_model",
                extra={
                    "small_model": self.small_model,
                    "api_base_1": self.api_base_1,
                    "proxy_1": self.proxy_1,
                    "error_type": type(e).__name__,
                    "error": str(e),
                },
            )
            logger.exception("Small model call raised an exception")
            return LLMResponse(
                content=f"Error calling small model: {str(e)}",
                finish_reason="error",
            )

    def get_default_model(self) -> str:
        """Get the default model."""
        return self.default_model
