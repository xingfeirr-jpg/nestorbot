#!/usr/bin/env python3
"""Migrate xMemory data to new embedding dimension (1024)."""

import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from nestorbot.xmemory.graph_store import GraphStore
from nestorbot.xmemory.types import Theme, Semantic, Episode
from nestorbot.providers.llm_provider import LiteLLMProvider


async def get_embedding(llm, text: str) -> list[float]:
    """Get embedding via LLM."""
    return await llm.get_embedding(text)


async def migrate():
    # Load .env from xmemory folder
    xmemory_env = PROJECT_ROOT / "nestorbot" / "xmemory" / ".env"
    if xmemory_env.exists():
        load_dotenv(xmemory_env)
    else:
        load_dotenv()

    # --- Init LLM provider (Zhipu embedding-2 = 1024 dim) ---
    config_path = PROJECT_ROOT / ".nestorbot" / "config.json"
    with open(config_path) as f:
        full_config = json.load(f)
    zhipu_config = full_config.get("providers", {}).get("zhipu", {})

    llm = LiteLLMProvider(
        api_key_1=zhipu_config.get("apiKey"),
        api_base_1=zhipu_config.get("apiBase"),
        embedding_model="embedding-2",
    )

    # --- Init GraphStore ---
    store = GraphStore()

    # --- Read existing data ---
    print("Reading existing data from Neo4j...")
    themes = store.execute_cypher(
        "MATCH (t:Theme) RETURN t.id as id, t.title as title, t.content as content,"
        " t.summary as summary, t.user_id as user_id, t.created_at as created_at,"
        " t.updated_at as updated_at, t.metadata as metadata"
    )
    semantics = store.execute_cypher(
        "MATCH (s:Semantic) RETURN s.id as id, s.content as content,"
        " s.user_id as user_id, s.created_at as created_at,"
        " s.metadata as metadata, s.theme_id as theme_id,"
        " s.episode_id as episode_id"
    )
    episodes = store.execute_cypher(
        "MATCH (e:Episode) RETURN e.id as id, e.summary as summary,"
        " e.user_id as user_id, e.start_time as start_time,"
        " e.end_time as end_time, e.metadata as metadata"
    )

    print(f"Found: {len(themes)} themes, {len(semantics)} semantics, {len(episodes)} episodes")

    # --- Clear all data ---
    print("Clearing existing data...")
    store.execute_cypher("MATCH (n) DETACH DELETE n")

    # --- Re-initialize schema with 1024 dim ---
    print("Re-initializing schema with 1024 dimension...")
    store.initialize_schema()

    # --- Re-store Episodes first (no theme_id needed) ---
    if episodes:
        print(f"\nRe-storing {len(episodes)} episodes (generating embeddings)...")
        skipped = 0
        for i, ep in enumerate(episodes):
            try:
                ep_id = ep.get("id", "")
                if not ep_id:
                    skipped += 1
                    continue
                summary = ep.get("summary", "") or ""
                if not summary:
                    skipped += 1
                    continue
                metadata_str = ep.get("metadata", "")
                if isinstance(metadata_str, str):
                    metadata = json.loads(metadata_str) if metadata_str else {}
                else:
                    metadata = metadata_str or {}

                embedding = await get_embedding(llm, summary)
                episode = Episode(
                    id=ep_id,
                    summary=summary,
                    messages=[],
                    embedding=embedding,
                    timestamp=ep.get("end_time", ""),
                    metadata=metadata,
                )
                store.add_episode(episode)
                if (i + 1) % 10 == 0:
                    print(f"  Progress: {i+1}/{len(episodes)}")
            except Exception as e:
                print(f"  Error storing episode {ep.get('id')}: {e}")
        if skipped:
            print(f"  Skipped {skipped} episodes (no id or empty summary)")
        print(f"  Done: {len(episodes) - skipped} episodes")

    # --- Re-store Semantics (episode_id must exist) ---
    if semantics:
        print(f"\nRe-storing {len(semantics)} semantics (generating embeddings)...")
        skipped = 0
        for i, sem in enumerate(semantics):
            try:
                ep_id = sem.get("episode_id")
                if not ep_id:
                    skipped += 1
                    continue

                sem_id = sem.get("id", "")
                content = sem.get("content", "") or ""
                if not content:
                    skipped += 1
                    continue

                metadata_str = sem.get("metadata", "")
                if isinstance(metadata_str, str):
                    metadata = json.loads(metadata_str) if metadata_str else {}
                else:
                    metadata = metadata_str or {}

                embedding = await get_embedding(llm, content)
                semantic = Semantic(
                    id=sem_id,
                    content=content,
                    embedding=embedding,
                    episode_id=ep_id,
                    theme_id=sem.get("theme_id"),
                    metadata=metadata,
                )
                store.add_semantic(semantic)
                if (i + 1) % 20 == 0:
                    print(f"  Progress: {i+1}/{len(semantics)}")
            except Exception as e:
                print(f"  Error storing semantic {sem.get('id')}: {e}")
        if skipped:
            print(f"  Skipped {skipped} semantics (no episode_id or empty content)")
        print(f"  Done: {len(semantics) - skipped} semantics")

    # --- Re-store Themes (generating embeddings from title + content) ---
    if themes:
        print(f"\nRe-storing {len(themes)} themes (generating embeddings)...")
        skipped = 0
        for i, theme in enumerate(themes):
            try:
                theme_id = theme.get("id", "")
                if not theme_id:
                    skipped += 1
                    continue
                title = theme.get("title", "") or ""
                content = theme.get("content", "") or ""
                metadata_str = theme.get("metadata", "")
                if isinstance(metadata_str, str):
                    metadata = json.loads(metadata_str) if metadata_str else {}
                else:
                    metadata = metadata_str or {}

                # Embedding from title + content
                embed_text = title if not content else f"{title}\n{content}"
                if not embed_text.strip():
                    skipped += 1
                    continue
                embedding = await get_embedding(llm, embed_text)
                theme_obj = Theme(
                    id=theme_id,
                    title=title,
                    embedding=embedding,
                    metadata=metadata,
                )
                store.add_theme(theme_obj)
                if (i + 1) % 5 == 0:
                    print(f"  Progress: {i+1}/{len(themes)}")
            except Exception as e:
                print(f"  Error storing theme {theme.get('id')}: {e}")
        if skipped:
            print(f"  Skipped {skipped} themes (no id or empty)")
        print(f"  Done: {len(themes) - skipped} themes")

    print("\nMigration complete! All data re-embedded with embedding-2 (1024 dimensions)")


if __name__ == "__main__":
    asyncio.run(migrate())
