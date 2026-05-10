"""Utility functions for nestorbot."""

import os
from pathlib import Path
from datetime import datetime
from typing import Dict
from loguru import logger


def ensure_dir(path: Path) -> Path:
    """Ensure a directory exists, creating it if necessary."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_nestorbot_home() -> Path:
    """
    Get the nestorbot home directory.

    Priority:
    1. NESTORBOT_HOME environment variable.
    2. .nestorbot directory in the current project root.
    3. Default to ~/.nestorbot.
    """
    env_home = os.environ.get("NESTORBOT_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()

    # Check project root (parent of nestorbot pkg directory)
    project_root = Path(__file__).parent.parent.parent.resolve()
    local_nestorbot = project_root / ".nestorbot"

    # If .nestorbot exists in project root, use it
    if local_nestorbot.exists() and local_nestorbot.is_dir():
        return local_nestorbot

    return (Path.home() / ".nestorbot").resolve()


def get_data_path() -> Path:
    """Get the nestorbot data directory."""
    return ensure_dir(get_nestorbot_home())


def get_workspace_path(workspace: str | None = None) -> Path:
    """
    Get the workspace path.

    Args:
        workspace: Optional workspace path. Defaults to [home]/workspace.

    Returns:
        Expanded and ensured workspace path.
    """
    if workspace:
        path = Path(workspace).expanduser()
    else:
        path = get_nestorbot_home() / "workspace"
    return ensure_dir(path)


def get_sessions_path() -> Path:
    """Get the sessions storage directory."""
    return ensure_dir(get_data_path() / "sessions")


def get_memory_path(workspace: Path | None = None) -> Path:
    """Get the memory directory within the workspace."""
    ws = workspace or get_workspace_path()
    return ensure_dir(ws / "memory")


def get_skills_path(workspace: Path | None = None) -> Path:
    """Get the skills directory within the workspace."""
    ws = workspace or get_workspace_path()
    return ensure_dir(ws / "skills")


def today_date() -> str:
    """Get today's date in YYYY-MM-DD format."""
    return datetime.now().strftime("%Y-%m-%d")


def timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now().isoformat()


def truncate_string(s: str, max_len: int = 100, suffix: str = "...") -> str:
    """Truncate a string to max length, adding suffix if truncated."""
    if len(s) <= max_len:
        return s
    return s[: max_len - len(suffix)] + suffix


def safe_filename(name: str) -> str:
    """Convert a string to a safe filename."""
    # Replace unsafe characters
    unsafe = '<>:"/\\|?*'
    for char in unsafe:
        name = name.replace(char, "_")
    return name.strip()


def parse_session_key(key: str) -> tuple[str, str]:
    """
    Parse a session key into channel and chat_id.

    Args:
        key: Session key in format "channel:chat_id"

    Returns:
        Tuple of (channel, chat_id)
    """
    parts = key.split(":", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid session key: {key}")
    return parts[0], parts[1]


def _load_prompts() -> Dict[str, str]:
    """Load prompt templates from xMemoryPrompt directory.
    
    Supports language switching via XMEMORY_PROMPT_LANG env var:
    - "zh" or "chinese": use xMemoryPrompt_zh (Chinese prompts)
    - "en" or "english": use xMemoryPrompt (English prompts, default)
    """
    # Determine language from environment variable
    lang = os.getenv("XMEMORY_PROMPT_LANG", "en").lower()
    if lang in ("zh", "chinese"):
        base_path = Path(__file__).parent.parent.parent / "xMemoryPrompt_zh"
    else:
        base_path = Path(__file__).parent.parent.parent / "xMemoryPrompt"
    
    prompts = {}
    try:
        prompts["boundary"] = (base_path / "BOUNDARY_DETECT.md").read_text(
            encoding="utf-8"
        )
        prompts["episode"] = (base_path / "EPISODIC_GENERATION.md").read_text(
            encoding="utf-8"
        )
        prompts["semantic"] = (base_path / "SEMANTIC_GENERATION.md").read_text(
            encoding="utf-8"
        )
        prompts["theme"] = (base_path / "THEME_GENERATION.md").read_text(
            encoding="utf-8"
        )
    except Exception as e:
        logger.error(f"Failed to load prompts from {base_path}: {e}")
        return {}
    return prompts
