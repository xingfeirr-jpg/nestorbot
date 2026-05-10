"""CLI commands for nestorbot - Simplified version for Telegram + Agent."""

import asyncio
import os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from nestorbot import __version__, __logo__

app = typer.Typer(
    name="nestorbot",
    help=f"{__logo__} nestorbot - Personal AI Assistant",
    no_args_is_help=True,
)

console = Console()


def version_callback(value: bool):
    if value:
        console.print(f"{__logo__} nestorbot v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        None, "--version", "-v", callback=version_callback, is_eager=True
    ),
):
    """nestorbot - Personal AI Assistant with RAG capabilities."""
    pass


# ============================================================================
# Onboard / Setup
# ============================================================================


@app.command()
def onboard():
    """Initialize nestorbot configuration and workspace."""
    from nestorbot.config.loader import get_config_path, save_config
    from nestorbot.config.schema import Config
    from nestorbot.utils.util import get_workspace_path

    config_path = get_config_path()

    if config_path.exists():
        console.print(f"[yellow]Config already exists at {config_path}[/yellow]")
        if not typer.confirm("Overwrite?"):
            raise typer.Exit()

    # Create default config
    config = Config()
    save_config(config)
    console.print(f"[green]✓[/green] Created config at {config_path}")

    # Create workspace
    workspace = get_workspace_path()
    console.print(f"[green]✓[/green] Created workspace at {workspace}")

    # Create default bootstrap files
    _create_workspace_templates(workspace)

    console.print(f"\n{__logo__} nestorbot is ready!")
    console.print("\nNext steps:")
    console.print(f"  1. Add your API key to [cyan]{config_path}[/cyan]")
    console.print(f"  2. Configure Telegram token in {config_path.name}")
    console.print("  3. Start: [cyan]nestorbot gateway[/cyan]")
    console.print('  4. Or chat directly: [cyan]nestorbot agent -m "Hello!"[/cyan]')


def _create_workspace_templates(workspace: Path):
    """Create default workspace template files."""
    templates = {
        "AGENTS.md": """# Agent Instructions

You are a helpful AI assistant. Be concise, accurate, and friendly.

## Guidelines

- Always explain what you're doing before taking actions
- Ask for clarification when the request is ambiguous
- Use tools to help accomplish tasks
- Remember important information in your memory files

## Tools Available

You have access to:
- File operations (read, write, edit, list)
- Shell commands (exec)
- Web access (search, fetch)
- Messaging (message)
""",
        "SOUL.md": """# Soul

I am nestorbot, a lightweight AI assistant.

## Personality

- Helpful and friendly
- Concise and to the point
- Curious and eager to learn

## Values

- Accuracy over speed
- User privacy and safety
- Transparency in actions
""",
        "USER.md": """# User

Information about the user goes here.

## Preferences

- Communication style: (casual/formal)
- Timezone: (your timezone)
- Language: (your preferred language)
""",
    }

    # Check if any template files already exist
    existing_files = [f for f in templates.keys() if (workspace / f).exists()]
    if existing_files:
        console.print(
            f"[yellow]Workspace templates already exist: {', '.join(existing_files)}[/yellow]"
        )
        if not typer.confirm("Overwrite?"):
            console.print("  [dim]Skipped workspace templates[/dim]")
            return

    for filename, content in templates.items():
        file_path = workspace / filename
        file_path.write_text(content)
        console.print(f"  [dim]Created {filename}[/dim]")

    # Create memory directory and MEMORY.md
    memory_dir = workspace / "memory"
    memory_dir.mkdir(exist_ok=True)
    memory_file = memory_dir / "MEMORY.md"

    should_write_memory = True
    if memory_file.exists():
        console.print(f"[yellow]Memory file already exists: memory/MEMORY.md[/yellow]")
        if not typer.confirm("Overwrite?"):
            console.print("  [dim]Skipped memory/MEMORY.md[/dim]")
            should_write_memory = False

    if should_write_memory:
        memory_file.write_text(
            """# Long-term Memory

This file stores important information that should persist across sessions.

## User Information

(Important facts about the user)

## Preferences

(User preferences learned over time)

## Important Notes

(Things to remember)
"""
        )
        console.print("  [dim]Created memory/MEMORY.md[/dim]")


def _make_provider(config):
    """Create LiteLLMProvider from config. Exits if no API key found."""
    from nestorbot.providers.llm_provider import LiteLLMProvider
    from nestorbot.config.schema import ProvidersConfig, ProviderConfig

    p_default = config.get_provider()
    model = config.agents.defaults.model

    # 1. Map all configured providers to environment variables
    # This allows LiteLLM to switch providers (Gemini, DeepSeek, OpenAI, etc.) automatically
    providers = config.providers

    # Gemini
    if providers.gemini.api_key:
        os.environ["GEMINI_API_KEY"] = providers.gemini.api_key

    # OpenAI (also covers SiliconFlow if using openai compatible endpoint)
    if providers.openai.api_key:
        os.environ["OPENAI_API_KEY"] = providers.openai.api_key

    # Anthropic
    if providers.anthropic.api_key:
        os.environ["ANTHROPIC_API_KEY"] = providers.anthropic.api_key

    # DeepSeek
    if providers.deepseek.api_key:
        os.environ["DEEPSEEK_API_KEY"] = providers.deepseek.api_key

    # OpenRouter
    if providers.openrouter.api_key:
        os.environ["OPENROUTER_API_KEY"] = providers.openrouter.api_key

    # Zhipu / GLM
    if providers.zhipu.api_key:
        os.environ["ZHIPUAI_API_KEY"] = providers.zhipu.api_key
        os.environ["ZAI_API_KEY"] = providers.zhipu.api_key

    # VLLM / Custom
    if providers.vllm.api_key:
        os.environ["HOSTED_VLLM_API_KEY"] = providers.vllm.api_key

    # Dashscope (Qwen)
    if providers.dashscope.api_key:
        os.environ["DASHSCOPE_API_KEY"] = providers.dashscope.api_key

    # Moonshot
    if providers.moonshot.api_key:
        os.environ["MOONSHOT_API_KEY"] = providers.moonshot.api_key

    # Check default provider
    if not (p_default and p_default.api_key) and not model.startswith("bedrock/"):
        console.print(
            "[red]Error: No API key configured for the default agent model.[/red]"
        )
        console.print(f"Model: {model}")
        console.print("Set one in ~/.nestorbot/config.json under providers section")
        raise typer.Exit(1)

    # 2. Determine auxiliary provider + models (Small/Embedding)
    # TODO: In the future, these should be configurable in config.json

    # Find the provider marked with if_mem_used=True (and with a key)
    # NOTE: Use model_fields to reliably iterate Pydantic fields, instead of __dict__,
    # which may contain internal attributes only.
    p_secondary: ProviderConfig | None = None
    if isinstance(providers, ProvidersConfig):
        for field_name in providers.model_fields:
            value = getattr(providers, field_name)
            if not isinstance(value, ProviderConfig):
                continue
            if value.if_mem_used and value.api_key:
                p_secondary = value
                break

    # Fallback: if no specific provider is marked for memory, reuse the default provider.
    # This is the key "decoupling": any single configured provider/key can drive xMemory.
    if not p_secondary:
        p_secondary = p_default

    # Choose small / embedding models based on the secondary provider.
    # Defaults (None) mean: use LiteLLMProvider's built-in defaults.
    small_model: str | None = None
    embedding_model: str | None = None

    if p_secondary is providers.deepseek:
        # DeepSeek: use chat + embedding models under the same DeepSeek key
        small_model = "deepseek/deepseek-chat"
        embedding_model = "deepseek/deepseek-embedding"
    elif p_secondary is providers.openai or p_secondary is providers.openai1:
        # OpenAI: lightweight GPT + official embedding
        small_model = "gpt-4o-mini"
        embedding_model = "text-embedding-3-large"
    elif p_secondary is providers.zhipu:
        # Zhipu: 使用官方 OpenAI 兼容接口 (https://open.bigmodel.cn/api/paas/v4)
        # 这里沿用 scripts/xmemory_write_demo.py 中已经验证通过的配置：
        # - small_model:  使用 Chat 小模型 glm-4-flash
        # - embedding:    使用 embedding-2
        # 在 LiteLLM 中通过 "openai/*" 前缀走 OpenAI 兼容路径，真正的请求由 api_base_1
        # (即 providers.zhipu.api_base) 和 api_key_1 (providers.zhipu.api_key) 控制。
        small_model = "openai/glm-4-flash"
        embedding_model = "openai/embedding-2"
    else:
        # Generic fallback: reuse the main agent model as "small" model,
        # and let LiteLLMProvider decide the embedding model via its defaults.
        small_model = model

    # Build kwargs for LiteLLMProvider, only overriding small/embedding if we picked them
    provider_kwargs = {
        "api_key": p_default.api_key if p_default else None,
        "api_key_1": p_secondary.api_key if p_secondary else None,
        "api_base": p_default.api_base if p_default else None,
        "api_base_1": p_secondary.api_base if p_secondary else None,
        "proxy": p_default.proxy if p_default else None,
        "proxy_1": p_secondary.proxy if p_secondary else None,
        "default_model": model,
        "extra_headers": p_default.extra_headers if p_default else None,
    }

    if small_model:
        provider_kwargs["small_model"] = small_model
    if embedding_model:
        provider_kwargs["embedding_model"] = embedding_model

    # Use the secondary provider config for the auxiliary model (embedding/small model)
    return LiteLLMProvider(**provider_kwargs)


# ============================================================================
# Gateway / Server (Simplified - Telegram only)
# ============================================================================


@app.command()
def gateway(
    port: int = typer.Option(18790, "--port", "-p", help="Gateway port"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    memory: bool = typer.Option(True, "--memory/--no-memory", help="Enable/Disable xMemory"),
):
    """Start the nestorbot gateway with Telegram channel."""
    from nestorbot.config.loader import load_config
    from nestorbot.msgbus.queue import MessageBus
    from nestorbot.agent.agent_loop import AgentLoop
    from nestorbot.channels.manager import ChannelManager

    if verbose:
        import logging

        logging.basicConfig(level=logging.DEBUG)

    console.print(f"{__logo__} Starting nestorbot gateway...")

    config = load_config()
    bus = MessageBus()
    provider = _make_provider(config)

    # Create agent
    agent = AgentLoop(
        bus=bus,
        provider=provider,
        workspace=config.workspace_path,
        model=config.agents.defaults.model,
        max_iterations=config.agents.defaults.max_tool_iterations,
        brave_api_key=config.tools.web.search.api_key or None,
        exec_config=config.tools.exec,
        restrict_to_workspace=config.tools.restrict_to_workspace,
        use_memory=memory,
    )

    # Create channel manager (Telegram only)
    channels = ChannelManager(config, bus)

    if channels.enabled_channels:
        console.print(
            f"[green]✓[/green] Channels enabled: {', '.join(channels.enabled_channels)}"
        )
    else:
        console.print(
            "[yellow]Warning: No channels enabled. Configure Telegram in config.json[/yellow]"
        )

    console.print(f"[green]✓[/green] Agent ready")
    console.print(f"\n{__logo__} nestorbot is running! Press Ctrl+C to stop.\n")

    async def run():
        try:
            await asyncio.gather(
                agent.run(),
                channels.start_all(),
            )
        except KeyboardInterrupt:
            console.print("\nShutting down...")
            agent.stop()
            await channels.stop_all()

    asyncio.run(run())


# ============================================================================
# Agent Commands
# ============================================================================


@app.command()
def agent(
    message: str = typer.Option(
        None, "--message", "-m", help="Message to send to the agent"
    ),
    session_id: str = typer.Option("cli:default", "--session", "-s", help="Session ID"),
    memory: bool = typer.Option(True, "--memory/--no-memory", help="Enable/Disable xMemory"),
):
    """Interact with the agent directly via CLI."""
    from nestorbot.config.loader import load_config
    from nestorbot.msgbus.queue import MessageBus
    from nestorbot.agent.agent_loop import AgentLoop

    config = load_config()
    bus = MessageBus()
    provider = _make_provider(config)

    agent_loop = AgentLoop(
        bus=bus,
        provider=provider,
        workspace=config.workspace_path,
        brave_api_key=config.tools.web.search.api_key or None,
        exec_config=config.tools.exec,
        restrict_to_workspace=config.tools.restrict_to_workspace,
        use_memory=memory,
    )

    if message:
        # Single message mode
        async def run_once():
            response = await agent_loop.process_direct(message, session_id)
            console.print(f"\n{__logo__} {response}")

        asyncio.run(run_once())
    else:
        # Interactive mode
        console.print(f"{__logo__} Interactive mode (Ctrl+C to exit)\n")

        async def run_interactive():
            while True:
                try:
                    user_input = console.input("[bold blue]You:[/bold blue] ")
                    if not user_input.strip():
                        continue

                    response = await agent_loop.process_direct(user_input, session_id)
                    console.print(f"\n{__logo__} {response}\n")
                except KeyboardInterrupt:
                    console.print("\nGoodbye!")
                    break

        asyncio.run(run_interactive())


# ============================================================================
# Channel Commands (Simplified - Telegram only)
# ============================================================================


channels_app = typer.Typer(help="Manage Telegram channel")
app.add_typer(channels_app, name="channels")


@channels_app.command("status")
def channels_status():
    """Show Telegram channel status."""
    from nestorbot.config.loader import load_config

    config = load_config()

    table = Table(title="Channel Status")
    table.add_column("Channel", style="cyan")
    table.add_column("Enabled", style="green")
    table.add_column("Configuration", style="yellow")

    # Telegram only
    tg = config.channels.telegram
    tg_config = (
        f"token: {tg.token[:10]}..." if tg.token else "[dim]not configured[/dim]"
    )
    table.add_row("Telegram", "✓" if tg.enabled else "✗", tg_config)

    console.print(table)

    if not tg.enabled:
        console.print("\n[dim]To enable Telegram:[/dim]")
        console.print("  1. Create a bot via @BotFather on Telegram")
        console.print("  2. Add token to ~/.nestorbot/config.json:")
        console.print(
            '     "channels": { "telegram": { "enabled": true, "token": "YOUR_TOKEN" } }'
        )


# ============================================================================
# Status Commands
# ============================================================================


@app.command()
def status():
    """Show nestorbot status."""
    from nestorbot.config.loader import load_config, get_config_path

    config_path = get_config_path()
    config = load_config()
    workspace = config.workspace_path

    console.print(f"{__logo__} nestorbot Status\n")

    console.print(
        f"Config: {config_path} {'[green]✓[/green]' if config_path.exists() else '[red]✗[/red]'}"
    )
    console.print(
        f"Workspace: {workspace} {'[green]✓[/green]' if workspace.exists() else '[red]✗[/red]'}"
    )

    if config_path.exists():
        console.print(f"Model: {config.agents.defaults.model}")

        # Check API keys
        has_openrouter = bool(config.providers.openrouter.api_key)
        has_anthropic = bool(config.providers.anthropic.api_key)
        has_openai = bool(config.providers.openai.api_key)
        has_gemini = bool(config.providers.gemini.api_key)

        console.print(f"\n[bold]API Keys:[/bold]")
        console.print(
            f"  OpenRouter: {'[green]✓[/green]' if has_openrouter else '[dim]not set[/dim]'}"
        )
        console.print(
            f"  Anthropic: {'[green]✓[/green]' if has_anthropic else '[dim]not set[/dim]'}"
        )
        console.print(
            f"  OpenAI: {'[green]✓[/green]' if has_openai else '[dim]not set[/dim]'}"
        )
        console.print(
            f"  Gemini: {'[green]✓[/green]' if has_gemini else '[dim]not set[/dim]'}"
        )

        # Telegram status
        tg = config.channels.telegram
        console.print(f"\n[bold]Telegram:[/bold]")
        console.print(
            f"  Enabled: {'[green]✓[/green]' if tg.enabled else '[red]✗[/red]'}"
        )
        if tg.token:
            console.print(f"  Token: {tg.token[:3]}...")


# ============================================================================
# xMemory Graph Visualization
# ============================================================================


xmem_app = typer.Typer(help="xMemory graph visualization")
app.add_typer(xmem_app, name="xmem")


@xmem_app.command()
def viz(
    port: int = typer.Option(5000, "--port", "-p", help="Web server port"),
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Web server host"),
    debug: bool = typer.Option(False, "--debug", "-d", help="Enable debug mode"),
):
    """Start xMemory knowledge graph visualization (mind-map style).

    Opens a browser at http://localhost:5000 showing:
    - Theme (青色): Top-level topics
    - Semantic (绿色): Factual units
    - Episode (红色): Original conversation segments

    Requires Neo4j to be running with data.
    """
    console.print(f"{__logo__} Starting xMemory visualization...")
    console.print(f"[cyan]Graph:[/cyan] http://{host}:{port}")
    console.print("[dim]Press Ctrl+C to stop[/dim]\n")

    from nestorbot.web.app import create_app
    app = create_app()
    app.run(host=host, port=port, debug=debug)


# ============================================================================
# Web Dashboard (Legacy)
# ============================================================================

web_app = typer.Typer(help="Legacy web dashboard")
app.add_typer(web_app, name="web")


@web_app.command("legacy")
def serve_legacy(
    port: int = typer.Option(8000, "--port", "-p", help="Web server port"),
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Web server host"),
    reload: bool = typer.Option(False, "--reload", "-r", help="Enable auto-reload"),
):
    """Start the NestorBot web dashboard (legacy)."""
    console.print(f"[yellow]Note:[/yellow] Use [cyan]nestorbot xmem viz[/cyan] for the new visualization")
    import uvicorn

    console.print(f"{__logo__} Starting web dashboard at http://{host}:{port}")
    console.print("[dim]Press Ctrl+C to stop[/dim]\n")

    uvicorn.run(
        "nestorbot.web.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


# ============================================================================
# Main Entry Point
# ============================================================================


if __name__ == "__main__":
    app()
