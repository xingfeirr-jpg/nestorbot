#!/usr/bin/env python3
"""Store benchmark_data.json into xMemory using the standard add_memory pipeline.

Usage:
    python scripts/store_benchmark_to_xmemory.py
"""

import asyncio
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

xmemory_env = PROJECT_ROOT / "nestorbot" / "xmemory" / ".env"
if xmemory_env.exists():
    load_dotenv(xmemory_env)

os.environ["XMEMORY_PROMPT_LANG"] = "zh"

from nestorbot.xmemory.graph_store import GraphStore
from nestorbot.xmemory.manager import xMemoryManager
from nestorbot.providers.llm_provider import LiteLLMProvider


async def main():
    # --- Load config ---
    config_path = PROJECT_ROOT / ".nestorbot" / "config.json"
    with open(config_path) as f:
        full_config = json.load(f)
    zhipu_config = full_config.get("providers", {}).get("zhipu", {})

    # --- Init LLM with zhipu (embedding-2 = 1024 dim) ---
    llm = LiteLLMProvider(
        api_key_1=zhipu_config.get("apiKey"),
        api_base_1=zhipu_config.get("apiBase"),
        default_model="glm-4-plus",
        small_model="glm-4-air",
        embedding_model="embedding-2",
    )

    # --- Init GraphStore ---
    store = GraphStore()

    # Drop old 2048-dim indexes before re-init so they recreate as 1024-dim
    print("Dropping old vector indexes (if any)...")
    store.drop_index("theme_embedding_index")
    store.drop_index("semantic_embedding_index")
    store.drop_index("episode_embedding_index")

    store.initialize_schema()

    # Clear old data (stored with wrong 2048-dim embeddings)
    print("Clearing existing nodes...")
    store.execute_cypher("MATCH (n) DETACH DELETE n")
    print("Old data cleared.")

    # --- Init xMemoryManager with FLUSH_EVERY_ADD ---
    xmem = xMemoryManager(store, llm)
    xmem.FLUSH_EVERY_ADD = True

    # --- Load benchmark data ---
    data_file = PROJECT_ROOT / "scripts" / "benchmark_data.json"
    with open(data_file, "r", encoding="utf-8") as f:
        interactions = json.load(f)

    print(f"Loaded {len(interactions)} interactions from {data_file.name}")

    # --- Group into [user, assistant] pairs ---
    pairs = []
    i = 0
    while i < len(interactions):
        if interactions[i]["role"] == "user":
            pair = [interactions[i]]
            if i + 1 < len(interactions) and interactions[i + 1]["role"] == "assistant":
                pair.append(interactions[i + 1])
                i += 2
            else:
                i += 1
            pairs.append(pair)
        else:
            i += 1

    print(f"Processing {len(pairs)} interaction pairs...")

    # --- Write each pair through add_memory ---
    for idx, pair in enumerate(pairs):
        user_msg = pair[0]
        print(f"\n[{idx+1}/{len(pairs)}] User: {user_msg['content'][:60]}...")
        await xmem.add_memory(pair)
        print(f"  -> Done (buffer flushed)")

    print(f"\nAll {len(pairs)} pairs stored to xMemory.")
    print("Schema: Episode -> Semantic -> Theme (hierarchy)")
    print("Embedding model: zhipu/embedding-2 (1024 dimensions)")


if __name__ == "__main__":
    asyncio.run(main())
