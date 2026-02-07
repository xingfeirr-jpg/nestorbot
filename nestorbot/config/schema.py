"""Configuration schema using Pydantic - Simplified for Telegram only."""

from pathlib import Path
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class TelegramConfig(BaseModel):
    """Telegram channel configuration."""

    enabled: bool = False
    token: str = ""  # Bot token from @BotFather
    allow_from: list[str] = Field(default_factory=list)  # Allowed user IDs or usernames
    proxy: str | None = None  # HTTP/SOCKS5 proxy URL, e.g. "http://127.0.0.1:7890"


class ChannelsConfig(BaseModel):
    """Configuration for chat channels - Telegram only."""

    telegram: TelegramConfig = Field(default_factory=TelegramConfig)


class AgentDefaults(BaseModel):
    """Default agent configuration."""

    workspace: str = "~/.nestorbot/workspace"
    model: str = "anthropic/claude-sonnet-4-20250514"
    max_tokens: int = 8192
    temperature: float = 0.7
    max_tool_iterations: int = 20


class AgentsConfig(BaseModel):
    """Agent configuration."""

    defaults: AgentDefaults = Field(default_factory=AgentDefaults)


class ProviderConfig(BaseModel):
    """LLM provider configuration."""

    api_key: str = ""
    api_base: str | None = None
    extra_headers: dict[str, str] | None = None


class ProvidersConfig(BaseModel):
    """Configuration for LLM providers."""

    anthropic: ProviderConfig = Field(default_factory=ProviderConfig)
    openai: ProviderConfig = Field(default_factory=ProviderConfig)
    openrouter: ProviderConfig = Field(default_factory=ProviderConfig)
    deepseek: ProviderConfig = Field(default_factory=ProviderConfig)
    groq: ProviderConfig = Field(default_factory=ProviderConfig)
    gemini: ProviderConfig = Field(default_factory=ProviderConfig)
    zhipu: ProviderConfig = Field(default_factory=ProviderConfig)
    dashscope: ProviderConfig = Field(default_factory=ProviderConfig)  # 阿里云通义千问
    moonshot: ProviderConfig = Field(default_factory=ProviderConfig)
    vllm: ProviderConfig = Field(default_factory=ProviderConfig)


class WebSearchConfig(BaseModel):
    """Web search tool configuration."""

    api_key: str = ""  # Brave Search API key
    max_results: int = 5


class WebToolsConfig(BaseModel):
    """Web tools configuration."""

    search: WebSearchConfig = Field(default_factory=WebSearchConfig)


class ExecToolConfig(BaseModel):
    """Shell exec tool configuration."""

    timeout: int = 60


class ToolsConfig(BaseModel):
    """Tools configuration."""

    web: WebToolsConfig = Field(default_factory=WebToolsConfig)
    exec: ExecToolConfig = Field(default_factory=ExecToolConfig)
    restrict_to_workspace: bool = False


# ============================================================================
# RAG Configuration (New for nestorbot)
# ============================================================================


class EmbeddingConfig(BaseModel):
    """Embedding model configuration for RAG."""

    provider: str = "openai"  # openai, local, huggingface
    model: str = "text-embedding-3-small"
    api_key: str | None = None  # If None, uses provider's key from ProvidersConfig
    api_base: str | None = None  # For local embedding server


class VectorStoreConfig(BaseModel):
    """Vector store configuration for RAG."""

    provider: str = "chromadb"  # chromadb, faiss, qdrant
    path: str = "~/.nestorbot/vectorstore"
    collection_name: str = "documents"


class ChunkingConfig(BaseModel):
    """Document chunking configuration."""

    chunk_size: int = 1000
    chunk_overlap: int = 200
    separators: list[str] = Field(default_factory=lambda: ["\n\n", "\n", " ", ""])


class RAGConfig(BaseModel):
    """RAG (Retrieval-Augmented Generation) configuration."""

    enabled: bool = True
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vectorstore: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    top_k: int = 5  # Number of chunks to retrieve
    score_threshold: float = 0.0  # Minimum similarity score (0.0 = no threshold)


# ============================================================================
# Root Configuration
# ============================================================================


class Config(BaseSettings):
    """Root configuration for nestorbot."""

    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)

    @property
    def workspace_path(self) -> Path:
        """Get expanded workspace path."""
        return Path(self.agents.defaults.workspace).expanduser()

    # Default base URLs for API gateways
    _GATEWAY_DEFAULTS = {
        "openrouter": "https://openrouter.ai/api/v1",
    }

    def get_provider(self, model: str | None = None) -> ProviderConfig | None:
        """Get matched provider config. Falls back to first available."""
        model = (model or self.agents.defaults.model).lower()
        p = self.providers

        # Keyword → provider mapping
        keyword_map = {
            "openrouter": p.openrouter,
            "deepseek": p.deepseek,
            "anthropic": p.anthropic,
            "claude": p.anthropic,
            "openai": p.openai,
            "gpt": p.openai,
            "gemini": p.gemini,
            "zhipu": p.zhipu,
            "glm": p.zhipu,
            "dashscope": p.dashscope,
            "qwen": p.dashscope,
            "groq": p.groq,
            "moonshot": p.moonshot,
            "kimi": p.moonshot,
            "vllm": p.vllm,
        }

        for kw, provider in keyword_map.items():
            if kw in model and provider.api_key:
                return provider

        # Fallback: gateways first, then specific providers
        all_providers = [
            p.openrouter,
            p.anthropic,
            p.openai,
            p.deepseek,
            p.gemini,
            p.zhipu,
            p.dashscope,
            p.moonshot,
            p.vllm,
            p.groq,
        ]
        return next((pr for pr in all_providers if pr.api_key), None)

    def get_api_key(self, model: str | None = None) -> str | None:
        """Get API key for the given model."""
        p = self.get_provider(model)
        return p.api_key if p else None

    def get_api_base(self, model: str | None = None) -> str | None:
        """Get API base URL for the given model."""
        p = self.get_provider(model)
        if p and p.api_base:
            return p.api_base
        # Default URLs for known gateways
        for name, url in self._GATEWAY_DEFAULTS.items():
            if p == getattr(self.providers, name):
                return url
        return None

    class Config:
        env_prefix = "NESTORBOT_"
        env_nested_delimiter = "__"
