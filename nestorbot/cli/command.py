"""CLI commands for nestorbot - Simplified version for Telegram + Agent."""

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from nestorbot import __version__, __logo__

app = typer.Typer(
    name="nestorbot",
    help=f"{__logo__} nestorbot - Personal AI Assistant with RAG",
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
    console.print("  1. Add your API key to [cyan]~/.nestorbot/config.json[/cyan]")
    console.print("  2. Configure Telegram token in config.json")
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

    # Create knowledge base directory for RAG
    knowledge_dir = workspace / "knowledge"
    knowledge_dir.mkdir(exist_ok=True)
    console.print("  [dim]Created knowledge/ (for RAG documents)[/dim]")


def _make_provider(config):
    """Create LiteLLMProvider from config. Exits if no API key found."""
    from nestorbot.providers.llm_provider import LiteLLMProvider

    p = config.get_provider()
    model = config.agents.defaults.model

    if not (p and p.api_key) and not model.startswith("bedrock/"):
        console.print("[red]Error: No API key configured.[/red]")
        console.print("Set one in ~/.nestorbot/config.json under providers section")
        raise typer.Exit(1)

    return LiteLLMProvider(
        api_key=p.api_key if p else None,
        api_base=config.get_api_base(),
        default_model=model,
        extra_headers=p.extra_headers if p else None,
    )


# ============================================================================
# Gateway / Server (Simplified - Telegram only)
# ============================================================================


@app.command()
def gateway(
    port: int = typer.Option(18790, "--port", "-p", help="Gateway port"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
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
            console.print(f"  Token: {tg.token[:10]}...")

        # Knowledge base status
        knowledge_dir = workspace / "knowledge"
        if knowledge_dir.exists():
            doc_count = len(list(knowledge_dir.glob("*")))
            console.print(f"\n[bold]Knowledge Base:[/bold]")
            console.print(f"  Documents: {doc_count}")


# ============================================================================
# RAG Commands (Placeholder - to be implemented)
# ============================================================================


rag_app = typer.Typer(help="Manage RAG knowledge base")
app.add_typer(rag_app, name="rag")


@rag_app.command("status")
def rag_status():
    """Show RAG knowledge base status."""
    from nestorbot.config.loader import load_config

    config = load_config()
    workspace = config.workspace_path
    knowledge_dir = workspace / "knowledge"

    console.print(f"{__logo__} RAG Knowledge Base Status\n")

    if not knowledge_dir.exists():
        console.print("[yellow]Knowledge base not initialized.[/yellow]")
        console.print("Run 'nestorbot onboard' first.")
        return

    # Count documents
    files = list(knowledge_dir.glob("**/*"))
    file_count = len([f for f in files if f.is_file()])

    console.print(f"Location: {knowledge_dir}")
    console.print(f"Documents: {file_count}")

    # TODO: Show vector store stats when RAG is implemented
    console.print("\n[dim]RAG indexing not yet implemented.[/dim]")


@rag_app.command("ingest")
def rag_ingest(
    file_path: str = typer.Argument(..., help="Path to file to ingest"),
):
    """Ingest a document into the knowledge base."""
    # TODO: Implement RAG ingestion
    console.print(f"[yellow]RAG ingestion not yet implemented.[/yellow]")
    console.print(f"File: {file_path}")
    console.print("\nThis feature will be added soon!")


@rag_app.command("search")
def rag_search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results"),
):
    """Search the knowledge base."""
    # TODO: Implement RAG search
    console.print(f"[yellow]RAG search not yet implemented.[/yellow]")
    console.print(f"Query: {query}")
    console.print(f"Top K: {top_k}")
    console.print("\nThis feature will be added soon!")


@rag_app.command("clear")
def rag_clear(
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Clear the knowledge base."""
    if not force:
        if not typer.confirm("This will delete all indexed documents. Continue?"):
            raise typer.Exit()

    # TODO: Implement RAG clear
    console.print(f"[yellow]RAG clear not yet implemented.[/yellow]")


if __name__ == "__main__":
    app()
