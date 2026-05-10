#!/usr/bin/env python3
"""
Benchmark script for comparing three memory systems in nestorbot:

1. xMemory (Neo4j graph-based hierarchical memory)
2. Chroma (plain vector database, naive RAG)
3. File-based memory (.nestorbot/workspace/memory/*.md)

Data Sources:
  - benchmark_data.json    # Seed interactions to store
  - benchmark_queries.json   # Test queries with expected keywords

Usage:
  python benchmark_memory.py --step clear       # 清空所有数据
  python benchmark_memory.py --step store-md   # 存数据到 File Memory
  python benchmark_memory.py --step store-neo4j # 存数据到 Neo4j
  python benchmark_memory.py --step store-chroma # 存数据到 Chroma
  python benchmark_memory.py --step store-all  # 存数据到所有系统
  python benchmark_memory.py --step query      # 执行查询测试
  python benchmark_memory.py --step full       # 完整执行全部逻辑
  python benchmark_memory.py --step results    # 仅显示上次结果

Features:
- Phase-based execution for flexible testing
- Token consumption tracking for both storage and retrieval
- Keyword hit rate and information density metrics
- Extensible: edit JSON files to add/modify test data
"""

import argparse
import asyncio
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

# Add project root to path so we can import nestorbot modules
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# ---------------------------------------------------------------------------
# Data loading from JSON files
# ---------------------------------------------------------------------------

SCRIPTS_DIR = Path(__file__).parent.resolve()
DATA_FILE = SCRIPTS_DIR / "benchmark_data.json"
QUERIES_FILE = SCRIPTS_DIR / "benchmark_queries.json"


def load_seed_interactions() -> list[dict]:
    """Load seed interactions from JSON file."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_benchmark_queries() -> list[dict]:
    """Load benchmark queries from JSON file."""
    if not QUERIES_FILE.exists():
        raise FileNotFoundError(f"Queries file not found: {QUERIES_FILE}")
    with open(QUERIES_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


# Load data at module level
SEED_INTERACTIONS = load_seed_interactions()
BENCHMARK_QUERIES = load_benchmark_queries()

logger.info(f"Loaded {len(SEED_INTERACTIONS)} interactions from {DATA_FILE.name}")
logger.info(f"Loaded {len(BENCHMARK_QUERIES)} queries from {QUERIES_FILE.name}")

# ---------------------------------------------------------------------------
# Result dataclasses - with token and quality metrics
# ---------------------------------------------------------------------------

@dataclass
class MemoryMetrics:
    """Metrics for a single query from one memory system."""

    query_id: str
    category: str
    system: str
    retrieval_time_ms: float
    retrieved_text: str
    retrieved_items_count: int
    keyword_hit_rate: float  # fraction of ground-truth keywords found
    keyword_hits: list[str]
    llm_quality_score: float | None  # 0-1, None if LLM unavailable
    raw_output: Any = None

    # Token metrics
    store_tokens: int = 0           # Tokens consumed during storage
    retrieval_tokens: int = 0        # Tokens consumed during retrieval
    context_tokens: int = 0         # Tokens in retrieved context
    igpt_score: float = 0.0        # Information Gain per Token = quality / tokens


@dataclass
class SystemBenchmarkResult:
    """Full benchmark results for one memory system."""

    system_name: str
    store_time_ms: float
    store_tokens: int = 0           # Total tokens used during storage
    query_results: list[MemoryMetrics] = field(default_factory=list)
    error: str | None = None


# ---------------------------------------------------------------------------
# Utility: LLM-assisted quality scoring with token tracking
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Estimate token count. Rough approximation: 1 token ≈ 4 chars for English."""
    return len(text) // 4


def llm_quality_score(query: str, retrieved: str, keywords: list[str]) -> float:
    """Use LLM to score retrieved content quality on a 0-1 scale."""
    return 0.0  # overridden when LLM is available


# ---------------------------------------------------------------------------
# 1. Clear all three stores
# ---------------------------------------------------------------------------

def clear_xmemory() -> bool:
    """Clear all data from Neo4j xMemory store and rebuild vector indices."""
    try:
        from nestorbot.xmemory.graph_store import GraphStore
        store = GraphStore()
        # Drop vector indices, clear all nodes, then recreate indices
        store.drop_index("theme_embedding_index")
        store.drop_index("semantic_embedding_index")
        store.drop_index("episode_embedding_index")
        store.clear_database()
        # Recreate indices with correct dimensions (2048 for Embedding-3)
        store.initialize_schema()
        logger.info("✓ Cleared xMemory (Neo4j) and rebuilt vector indices")
        return True
    except Exception as e:
        logger.warning(f"✗ xMemory clear failed: {e}")
        return False


def clear_chroma(db_path: Path) -> bool:
    """Drop the Chroma SQLite database and rebuild empty."""
    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cur.fetchall()
        for (tbl,) in tables:
            cur.execute(f"DROP TABLE IF EXISTS {tbl}")
        conn.commit()
        conn.close()
        # Re-create empty DB
        import chromadb
        _client = chromadb.PersistentClient(path=str(db_path.parent))
        # Create a fresh collection (this also creates the .sqlite3 file)
        try:
            _client.delete_collection("benchmark_memory")
        except Exception:
            pass  # Collection may not exist yet
        _client.create_collection("benchmark_memory")
        logger.info(f"✓ Cleared Chroma DB at {db_path}")
        return True
    except Exception as e:
        logger.warning(f"✗ Chroma clear failed: {e}")
        return False


def clear_file_memory(memory_dir: Path) -> bool:
    """Delete all .md files in the memory directory."""
    try:
        if memory_dir.exists():
            for md_file in memory_dir.glob("*.md"):
                md_file.unlink()
            logger.info(f"✓ Cleared file memory: {len(list(memory_dir.glob('*.md')))} files deleted")
        return True
    except Exception as e:
        logger.warning(f"✗ File memory clear failed: {e}")
        return False


# ---------------------------------------------------------------------------
# 2. Storage functions with token tracking
# ---------------------------------------------------------------------------

class TokenCounter:
    """Track token usage during storage and retrieval."""
    def __init__(self):
        self.store_tokens = 0
        self.retrieval_tokens = 0

    def add_store_tokens(self, tokens: int):
        self.store_tokens += tokens

    def add_retrieval_tokens(self, tokens: int):
        self.retrieval_tokens += tokens

    def reset_retrieval(self):
        self.retrieval_tokens = 0


async def store_xmemory(
    interactions: list[dict],
    llm_provider,
    manager,
    token_counter: TokenCounter = None,
) -> tuple[float, int]:
    """Store all seed interactions in xMemory. Returns (time_ms, tokens_used)."""
    import time

    t0 = time.perf_counter()
    tokens_used = 0

    # Process in pairs (user + assistant)
    i = 0
    while i < len(interactions):
        batch = [interactions[i]]
        if i + 1 < len(interactions) and interactions[i + 1]["role"] == "assistant":
            batch.append(interactions[i + 1])

        # Track tokens before LLM calls
        if token_counter:
            initial_tokens = manager.store._get_total_tokens() if hasattr(manager.store, '_get_total_tokens') else 0

        await manager.add_memory(batch)

        # Estimate tokens used (rough: each LLM call ~500-2000 tokens)
        if token_counter:
            final_tokens = manager.store._get_total_tokens() if hasattr(manager.store, '_get_total_tokens') else 0
            tokens_used += max(0, final_tokens - initial_tokens)

        i += len(batch)

    # Force flush any remaining buffer
    if manager.buffer:
        await manager._process_episode(manager.buffer)
        manager.buffer = []

    elapsed = (time.perf_counter() - t0) * 1000
    return elapsed, tokens_used


async def store_chroma(
    interactions: list[dict],
    db_path: Path,
    embed_fn,
    token_counter: TokenCounter = None,
) -> tuple[float, int]:
    """Store all seed interactions in Chroma. Returns (time_ms, tokens_used)."""
    import time

    t0 = time.perf_counter()
    tokens_used = 0

    try:
        import chromadb
    except ImportError:
        logger.warning("Chroma not installed — skipping Chroma storage")
        return -1, 0

    client = chromadb.PersistentClient(path=str(db_path.parent))
    # Recreate collection to ensure clean state
    try:
        client.delete_collection("benchmark_memory")
    except Exception:
        pass
    coll = client.create_collection("benchmark_memory")

    texts = []
    metadatas = []
    ids = []

    for i, msg in enumerate(interactions):
        texts.append(f"[{msg['role']}] {msg['content']}")
        metadatas.append({
            "role": msg["role"],
            "timestamp": msg["timestamp"],
        })
        ids.append(f"msg_{i:03d}")

    # Batch embed all texts
    if texts:
        for text in texts:
            query_emb = await embed_fn(text)
            tokens_used += estimate_tokens(text)  # Rough estimate for embedding
        embeddings = [await embed_fn(text) for text in texts]
        coll.add(documents=texts, embeddings=embeddings, metadatas=metadatas, ids=ids)

    elapsed = (time.perf_counter() - t0) * 1000
    return elapsed, tokens_used


def store_file_memory(
    interactions: list[dict],
    memory_dir: Path,
    token_counter: TokenCounter = None,
) -> tuple[float, int]:
    """Store interactions as chronological markdown files in memory_dir."""
    import time

    t0 = time.perf_counter()
    tokens_used = 0

    memory_dir.mkdir(parents=True, exist_ok=True)

    # Group into interaction pairs
    i = 0
    file_idx = 0
    while i < len(interactions):
        batch = [interactions[i]]
        date = interactions[i]["timestamp"][:10]

        # Find next assistant response if available
        if i + 1 < len(interactions) and interactions[i + 1]["role"] == "assistant":
            batch.append(interactions[i + 1])
            i += 2
        else:
            i += 1

        file_idx += 1
        content_lines = [
            f"# Memory Entry {file_idx:03d}",
            f"Date: {date}",
            "",
        ]
        for msg in batch:
            content_lines.append(f"## {msg['role'].capitalize()} ({msg['timestamp']})")
            content_lines.append(msg["content"])
            content_lines.append("")

        filename = memory_dir / f"memory_{file_idx:03d}_{date}.md"
        filename.write_text("\n".join(content_lines), encoding="utf-8")

        # Track tokens
        tokens_used += estimate_tokens("\n".join(content_lines))

    elapsed = (time.perf_counter() - t0) * 1000
    return elapsed, tokens_used


# ---------------------------------------------------------------------------
# 3. Retrieval functions
# ---------------------------------------------------------------------------

async def retrieve_xmemory(
    query: str,
    retriever,
    embed_fn,
    token_counter: TokenCounter = None,
) -> MemoryMetrics:
    """Retrieve from xMemory."""
    import time

    t0 = time.perf_counter()
    raw = await retriever.retrieve(query)
    elapsed = (time.perf_counter() - t0) * 1000

    # Track retrieval tokens
    retrieval_tokens = estimate_tokens(raw) if raw else 0
    if token_counter:
        token_counter.add_retrieval_tokens(retrieval_tokens)

    return MemoryMetrics(
        query_id="",
        category="",
        system="xMemory (Neo4j)",
        retrieval_time_ms=elapsed,
        retrieved_text=raw,
        retrieved_items_count=0,
        keyword_hit_rate=0.0,
        keyword_hits=[],
        llm_quality_score=None,
        raw_output=raw,
        retrieval_tokens=retrieval_tokens,
        context_tokens=retrieval_tokens,
    )


async def retrieve_chroma(
    query: str,
    db_path: Path,
    embed_fn,
    top_k: int = 5,
    token_counter: TokenCounter = None,
) -> MemoryMetrics:
    """Retrieve from Chroma vector store."""
    import time

    t0 = time.perf_counter()
    retrieval_tokens = 0

    try:
        import chromadb
    except ImportError:
        return _failed_metrics("Chroma not installed", query)

    try:
        client = chromadb.PersistentClient(path=str(db_path.parent))
        coll = client.get_collection("benchmark_memory")
        query_emb = await embed_fn(query)
        results = coll.query(query_embeddings=[query_emb], n_results=top_k)
        texts = results.get("documents", [[]])[0]
        raw = "\n\n---\n\n".join(texts) if texts else ""
        count = len(texts)
        retrieval_tokens = estimate_tokens(raw) if raw else 0
    except Exception as e:
        raw = f"Chroma retrieval error: {e}"
        count = 0

    elapsed = (time.perf_counter() - t0) * 1000

    if token_counter:
        token_counter.add_retrieval_tokens(retrieval_tokens)

    return MemoryMetrics(
        query_id="",
        category="",
        system="Chroma (Vector DB)",
        retrieval_time_ms=elapsed,
        retrieved_text=raw,
        retrieved_items_count=count,
        keyword_hit_rate=0.0,
        keyword_hits=[],
        llm_quality_score=None,
        raw_output=raw,
        retrieval_tokens=retrieval_tokens,
        context_tokens=retrieval_tokens,
    )


def retrieve_file_memory(
    query: str,
    memory_dir: Path,
    token_counter: TokenCounter = None,
) -> MemoryMetrics:
    """Retrieve from file memory by keyword + embedding search."""
    import time

    t0 = time.perf_counter()

    if not memory_dir.exists():
        return _failed_metrics("Memory directory not found", query)

    files = list(memory_dir.glob("*.md"))
    if not files:
        return _failed_metrics("No memory files found", query)

    # Simple keyword overlap scoring + text concatenation
    query_lower = query.lower()
    scores = []
    for f in files:
        content = f.read_text(encoding="utf-8").lower()
        # Count keyword matches as a proxy for relevance
        score = sum(1 for kw in query_lower.split() if kw in content)
        scores.append((f, score, content))

    scores.sort(key=lambda x: x[1], reverse=True)
    top_texts = [s[2] for s in scores[:5]]
    raw = "\n\n---\n\n".join(top_texts)

    retrieval_tokens = estimate_tokens(raw) if raw else 0
    if token_counter:
        token_counter.add_retrieval_tokens(retrieval_tokens)

    elapsed = (time.perf_counter() - t0) * 1000

    return MemoryMetrics(
        query_id="",
        category="",
        system="File Memory (.md)",
        retrieval_time_ms=elapsed,
        retrieved_text=raw,
        retrieved_items_count=len(top_texts),
        keyword_hit_rate=0.0,
        keyword_hits=[],
        llm_quality_score=None,
        raw_output=raw,
        retrieval_tokens=retrieval_tokens,
        context_tokens=retrieval_tokens,
    )


def _failed_metrics(reason: str, query: str) -> MemoryMetrics:
    return MemoryMetrics(
        query_id="",
        category="",
        system="unknown",
        retrieval_time_ms=-1,
        retrieved_text=f"Error: {reason}",
        retrieved_items_count=0,
        keyword_hit_rate=0.0,
        keyword_hits=[],
        llm_quality_score=None,
    )


# ---------------------------------------------------------------------------
# 4. Evaluation helpers - Extended with IGpT calculation
# ---------------------------------------------------------------------------

def compute_keyword_metrics(retrieved: str, keywords: list[str]) -> tuple[float, list[str]]:
    """Compute keyword hit rate and list of hits."""
    retrieved_lower = retrieved.lower()
    hits = [kw for kw in keywords if kw.lower() in retrieved_lower]
    rate = len(hits) / len(keywords) if keywords else 0.0
    return rate, hits


def compute_igpt(metrics: MemoryMetrics) -> float:
    """
    Compute Information Gain per Token (IGpT) score.

    IGpT = Quality_Score / Total_Tokens_Used

    Where:
    - Quality_Score: keyword_hit_rate * llm_quality_score (or just keyword_hit_rate if LLM unavailable)
    - Total_Tokens: store_tokens + retrieval_tokens + context_tokens

    Higher IGpT means more efficient memory system - better quality per token spent.
    """
    # Use LLM quality score if available, otherwise fall back to keyword hit rate
    quality = metrics.llm_quality_score if metrics.llm_quality_score is not None and metrics.llm_quality_score >= 0 else metrics.keyword_hit_rate

    # Total tokens consumed
    total_tokens = metrics.store_tokens + metrics.retrieval_tokens + metrics.context_tokens

    if total_tokens == 0:
        return 0.0

    return quality / total_tokens * 1000  # Scale to reasonable range


def rate_by_llm(query: str, retrieved: str, keywords: list[str], llm_provider) -> float:
    """Ask the LLM to rate retrieval quality 0-10, normalize to 0-1."""
    if llm_provider is None:
        return -1.0

    keyword_list = ", ".join(keywords[:8])
    prompt = f"""Rate how well the retrieved context answers the query.
Score 0-10 (0 = completely irrelevant, 10 = perfectly answers the query).
Only respond with a single number from 0 to 10.

Query: {query}

Retrieved context:
{retrieved[:1500]}

Expected keywords: {keyword_list}

Score (0-10):"""

    try:
        import asyncio
        resp = asyncio.run(
            llm_provider.chat_small_model([{"role": "user", "content": prompt}])
        )
        content = resp.content or ""
        match = re.search(r"\d+", content)
        if match:
            score = float(match.group())
            return max(0.0, min(1.0, score / 10.0))
    except Exception:
        pass
    return -1.0


# ---------------------------------------------------------------------------
# 5. Print comparison table with metrics
# ---------------------------------------------------------------------------

def print_comparison_table(results: dict[str, SystemBenchmarkResult]):
    """Print a formatted comparison of all systems."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        from rich import print as rprint
        console = Console()
        RICH = True
    except ImportError:
        RICH = False

    # Header with metrics
    header = (
        f"{'Query':<6} {'Category':<20} {'System':<18} "
        f"{'Time(ms)':>10} {'Tokens':>8} {'KWRate':>8} {'IGpT':>10}"
    )
    print("\n" + "=" * 130)
    print(f"{'Query':<6} {'Category':<20} {'System':<18} {'Time(ms)':>10} {'Tokens':>8} {'KWRate':>8} {'IGpT':>10}")
    print("-" * 130)

    all_metrics = []
    for sys_name, res in results.items():
        if res.error:
            print(f"{'---':<6} {'---':<20} {sys_name:<18} ERROR: {res.error}")
            continue
        for m in res.query_results:
            # Compute IGpT for this metric
            igpt = compute_igpt(m)
            m.igpt_score = igpt

            all_metrics.append({
                'query_id': m.query_id,
                'category': m.category,
                'system': m.system,
                'time_ms': m.retrieval_time_ms,
                'tokens': m.retrieval_tokens + m.context_tokens,
                'kw_rate': m.keyword_hit_rate,
                'igpt': igpt,
            })

            time_str = f"{m.retrieval_time_ms:.1f}" if m.retrieval_time_ms >= 0 else "ERR"
            tokens_str = f"{m.retrieval_tokens + m.context_tokens}"
            kw_str = f"{m.keyword_hit_rate:.2f}"
            igpt_str = f"{igpt:.4f}"
            print(f"{m.query_id:<6} {m.category:<20} {m.system:<18} {time_str:>10} {tokens_str:>8} {kw_str:>8} {igpt_str:>10}")

    print("=" * 130)

    # Aggregate statistics
    print("\n" + "=" * 80)
    print("--- Aggregate Statistics ---")
    print("=" * 80)

    systems = list(results.keys())
    for sys_name in systems:
        res = results[sys_name]
        if res.error:
            print(f"\n  {sys_name:<25}: ERROR — {res.error}")
            continue
        metrics_list = res.query_results
        if not metrics_list:
            print(f"\n  {sys_name:<25}: No results")
            continue

        valid = [m for m in metrics_list if m.retrieval_time_ms >= 0]

        # Basic metrics
        avg_time = sum(m.retrieval_time_ms for m in valid) / len(valid) if valid else 0
        avg_kw = sum(m.keyword_hit_rate for m in valid) / len(valid) if valid else 0

        # Token metrics
        total_store_tokens = res.store_tokens
        total_retrieval_tokens = sum(m.retrieval_tokens for m in valid)
        total_context_tokens = sum(m.context_tokens for m in valid)
        total_tokens = total_store_tokens + total_retrieval_tokens + total_context_tokens

        # IGpT metrics
        igpt_scores = [compute_igpt(m) for m in valid]
        avg_igpt = sum(igpt_scores) / len(igpt_scores) if igpt_scores else 0
        max_igpt = max(igpt_scores) if igpt_scores else 0

        # Information density: context tokens / retrieved items
        avg_density = total_context_tokens / len(valid) if valid else 0

        store_time = res.store_time_ms

        print(f"\n  {sys_name}")
        print(f"    {'─' * 50}")
        print(f"    [Time]")
        print(f"      Store time:          {store_time:>10.1f} ms")
        print(f"      Avg retrieval time: {avg_time:>10.1f} ms")
        print(f"    [Tokens]")
        print(f"      Store tokens:       {total_store_tokens:>10,}")
        print(f"      Retrieval tokens:   {total_retrieval_tokens:>10,}")
        print(f"      Context tokens:     {total_context_tokens:>10,}")
        print(f"      Total tokens:       {total_tokens:>10,}")
        print(f"    [Quality]")
        print(f"      Avg keyword hit:    {avg_kw:>10.2%}")
        print(f"    [Metrics]")
        print(f"      Avg IGpT:           {avg_igpt:>10.4f}")
        print(f"      Max IGpT:           {max_igpt:>10.4f}")
        print(f"      Avg context density:{avg_density:>10.0f} chars/query")
        print()


def save_results(results: dict[str, SystemBenchmarkResult], output_path: Path):
    """Save benchmark results to JSON file."""
    serializable = {}
    for sys_name, res in results.items():
        serializable[sys_name] = {
            'system_name': res.system_name,
            'store_time_ms': res.store_time_ms,
            'store_tokens': res.store_tokens,
            'error': res.error,
            'query_results': [
                {
                    'query_id': m.query_id,
                    'category': m.category,
                    'system': m.system,
                    'retrieval_time_ms': m.retrieval_time_ms,
                    'retrieved_items_count': m.retrieved_items_count,
                    'keyword_hit_rate': m.keyword_hit_rate,
                    'keyword_hits': m.keyword_hits,
                    'llm_quality_score': m.llm_quality_score,
                    'store_tokens': m.store_tokens,
                    'retrieval_tokens': m.retrieval_tokens,
                    'context_tokens': m.context_tokens,
                    'igpt_score': m.igpt_score,
                }
                for m in res.query_results
            ]
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {output_path}")


def save_results_markdown(results: dict[str, SystemBenchmarkResult], output_path: Path):
    """Generate and save benchmark results as Markdown report."""

    lines = [
        "# Memory Systems Benchmark Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "---",
        "",
    ]

    systems = list(results.keys())

    # Summary table
    lines.append("## Summary")
    lines.append("")
    lines.append("| System | Store Time (ms) | Store Tokens | Avg Retrieval (ms) | Avg KW Rate | Avg IGpT |")
    lines.append("|---|---|---|---|---|---|")

    for sys_name in systems:
        res = results[sys_name]
        if res.error:
            continue
        valid = [m for m in res.query_results if m.retrieval_time_ms >= 0]
        if not valid:
            continue

        avg_time = sum(m.retrieval_time_ms for m in valid) / len(valid)
        avg_kw = sum(m.keyword_hit_rate for m in valid) / len(valid)
        igpt_scores = [compute_igpt(m) for m in valid]
        avg_igpt = sum(igpt_scores) / len(igpt_scores) if igpt_scores else 0

        lines.append(f"| {sys_name} | {res.store_time_ms:.1f} | {res.store_tokens:,} | {avg_time:.1f} | {avg_kw:.2%} | {avg_igpt:.4f} |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Detailed Results")
    lines.append("")

    # Per-query results
    for q_idx in range(len(BENCHMARK_QUERIES)):
        q = BENCHMARK_QUERIES[q_idx]
        lines.append(f"### {q['id']}: {q['query']}")
        lines.append("")
        lines.append(f"**Category:** {q['category']}")
        lines.append(f"**Expected Keywords:** {', '.join(q['ground_truth_keywords'])}")
        lines.append("")
        lines.append("| System | Time (ms) | KW Rate | KW Hits | IGpT |")
        lines.append("|---|---|---|---|---|")

        for sys_name in systems:
            res = results[sys_name]
            if res.error or q_idx >= len(res.query_results):
                continue
            m = res.query_results[q_idx]
            igpt = compute_igpt(m)
            hits_str = ", ".join(m.keyword_hits[:5]) if m.keyword_hits else "-"
            lines.append(f"| {sys_name} | {m.retrieval_time_ms:.1f} | {m.keyword_hit_rate:.2f} | {hits_str} | {igpt:.4f} |")

        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("*Generated by benchmark_memory.py*")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    logger.info(f"Markdown report saved to {output_path}")


def load_results(input_path: Path) -> dict[str, SystemBenchmarkResult]:
    """Load benchmark results from JSON file."""
    if not input_path.exists():
        logger.warning(f"No results file found at {input_path}")
        return {}

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = {}
    for sys_name, res_data in data.items():
        results[sys_name] = SystemBenchmarkResult(
            system_name=res_data['system_name'],
            store_time_ms=res_data['store_time_ms'],
            store_tokens=res_data.get('store_tokens', 0),
            error=res_data.get('error'),
            query_results=[
                MemoryMetrics(
                    query_id=m['query_id'],
                    category=m['category'],
                    system=m['system'],
                    retrieval_time_ms=m['retrieval_time_ms'],
                    retrieved_text='',
                    retrieved_items_count=m['retrieved_items_count'],
                    keyword_hit_rate=m['keyword_hit_rate'],
                    keyword_hits=m['keyword_hits'],
                    llm_quality_score=m.get('llm_quality_score'),
                    store_tokens=m.get('store_tokens', 0),
                    retrieval_tokens=m.get('retrieval_tokens', 0),
                    context_tokens=m.get('context_tokens', 0),
                    igpt_score=m.get('igpt_score', 0.0),
                )
                for m in res_data.get('query_results', [])
            ]
        )

    return results


# ---------------------------------------------------------------------------
# 6. Main benchmark orchestrator - Phase-based execution
# ---------------------------------------------------------------------------

async def step_clear():
    """Step 1: Clear all memory stores."""
    print("\n" + "=" * 60)
    print("  Step 1: Clear All Memory Stores")
    print("=" * 60)

    workspace = Path("d:/A_workspace/nestorbot/.nestorbot/workspace")
    chroma_db = workspace / "base_rag_db" / "chroma.sqlite3"
    memory_dir = workspace / "memory"

    print(f"\nChroma DB: {chroma_db}")
    print(f"Memory dir: {memory_dir}")

    print("\n[1/3] Clearing xMemory (Neo4j)...")
    clear_xmemory()

    print("\n[2/3] Clearing Chroma...")
    clear_chroma(chroma_db)

    print("\n[3/3] Clearing File Memory...")
    clear_file_memory(memory_dir)

    print("\n✓ All stores cleared successfully!")
    return True


async def step_store_md():
    """Step 2: Store data to File Memory only."""
    print("\n" + "=" * 60)
    print("  Step 2: Store Data to File Memory (.md)")
    print("=" * 60)

    workspace = Path("d:/A_workspace/nestorbot/.nestorbot/workspace")
    memory_dir = workspace / "memory"

    token_counter = TokenCounter()
    store_time, tokens = store_file_memory(SEED_INTERACTIONS, memory_dir, token_counter)

    print(f"\n✓ File Memory storage complete:")
    print(f"  Time: {store_time:.1f} ms")
    print(f"  Tokens: {tokens:,}")
    print(f"  Files created: {len(list(memory_dir.glob('*.md')))}")

    return {'file_memory': {'store_time_ms': store_time, 'store_tokens': tokens}}


async def step_store_neo4j():
    """Step 3: Store data to Neo4j xMemory only."""
    print("\n" + "=" * 60)
    print("  Step 3: Store Data to Neo4j xMemory")
    print("=" * 60)

    from nestorbot.xmemory.graph_store import GraphStore
    from nestorbot.xmemory.manager import xMemoryManager
    from nestorbot.providers.llm_provider import LiteLLMProvider

    # Load LLM provider
    config_path = Path(__file__).parent.parent / ".nestorbot" / "config.json"
    with open(config_path) as f:
        full_config = json.load(f)
    zhipu_config = full_config.get("providers", {}).get("zhipu", {})
    deepseek_config = full_config.get("providers", {}).get("deepseek", {})

    llm = LiteLLMProvider(
        api_key=deepseek_config.get("apiKey") or None,
        api_base=deepseek_config.get("apiBase") or None,
        api_key_1=zhipu_config.get("apiKey"),
        api_base_1=zhipu_config.get("apiBase"),
        default_model="deepseek/deepseek-chat",
        small_model="glm-4-plus",
        embedding_model="embedding-3",
    )

    xmem_store = GraphStore()
    xmem_store.initialize_schema()
    xmem_manager = xMemoryManager(xmem_store, llm)

    token_counter = TokenCounter()
    print(f"\nStoring {len(SEED_INTERACTIONS)} interactions to xMemory...")
    print("(This may take a while due to LLM processing for semantic extraction)")

    store_time, tokens = await store_xmemory(SEED_INTERACTIONS, llm, xmem_manager, token_counter)

    print(f"\n✓ xMemory storage complete:")
    print(f"  Time: {store_time:.1f} ms ({store_time/1000:.1f}s)")
    print(f"  Estimated tokens: {tokens:,}")

    return {'xmemory': {'store_time_ms': store_time, 'store_tokens': tokens}}


async def step_store_chroma():
    """Step 4: Store data to Chroma only."""
    print("\n" + "=" * 60)
    print("  Step 4: Store Data to Chroma (Vector DB)")
    print("=" * 60)

    from nestorbot.providers.llm_provider import LiteLLMProvider

    workspace = Path("d:/A_workspace/nestorbot/.nestorbot/workspace")
    chroma_db = workspace / "base_rag_db" / "chroma.sqlite3"

    # Load LLM provider
    config_path = Path(__file__).parent.parent / ".nestorbot" / "config.json"
    with open(config_path) as f:
        full_config = json.load(f)
    zhipu_config = full_config.get("providers", {}).get("zhipu", {})
    deepseek_config = full_config.get("providers", {}).get("deepseek", {})

    llm = LiteLLMProvider(
        api_key=deepseek_config.get("apiKey") or None,
        api_base=deepseek_config.get("apiBase") or None,
        api_key_1=zhipu_config.get("apiKey"),
        api_base_1=zhipu_config.get("apiBase"),
        default_model="deepseek/deepseek-chat",
        small_model="glm-4-plus",
        embedding_model="embedding-3",
    )

    async def embed_fn(text: str) -> list[float]:
        return await llm.get_embedding(text)

    token_counter = TokenCounter()
    print(f"\nStoring {len(SEED_INTERACTIONS)} interactions to Chroma...")

    store_time, tokens = await store_chroma(SEED_INTERACTIONS, chroma_db, embed_fn, token_counter)

    print(f"\n✓ Chroma storage complete:")
    print(f"  Time: {store_time:.1f} ms")
    print(f"  Tokens: {tokens:,}")

    return {'chroma': {'store_time_ms': store_time, 'store_tokens': tokens}}


async def step_store_all():
    """Step 5: Store data to all systems."""
    print("\n" + "=" * 60)
    print("  Step 5: Store Data to All Systems")
    print("=" * 60)

    results = {}

    # File Memory
    print("\n[1/3] Storing to File Memory...")
    result = await step_store_md()
    results.update(result)

    # xMemory
    print("\n[2/3] Storing to Neo4j xMemory...")
    result = await step_store_neo4j()
    results.update(result)

    # Chroma
    print("\n[3/3] Storing to Chroma...")
    result = await step_store_chroma()
    results.update(result)

    # Summary
    print("\n" + "-" * 40)
    print("Storage Summary:")
    print("-" * 40)
    for sys_name, data in results.items():
        print(f"  {sys_name:<15}: {data['store_time_ms']:>10.1f} ms | {data['store_tokens']:>8,} tokens")

    return results


async def step_query_only():
    """Step: Run queries only against existing stored data (no re-storage)."""
    print("\n" + "=" * 60)
    print("  Query Only: Run queries against existing stored data")
    print("=" * 60)

    from nestorbot.xmemory.graph_store import GraphStore
    from nestorbot.xmemory.retriever import xMemoryRetriever
    from nestorbot.providers.llm_provider import LiteLLMProvider

    workspace = Path("d:/A_workspace/nestorbot/.nestorbot/workspace")
    chroma_db = workspace / "base_rag_db" / "chroma.sqlite3"
    memory_dir = workspace / "memory"

    # Load LLM provider
    config_path = Path(__file__).parent.parent / ".nestorbot" / "config.json"
    with open(config_path) as f:
        full_config = json.load(f)
    zhipu_config = full_config.get("providers", {}).get("zhipu", {})
    deepseek_config = full_config.get("providers", {}).get("deepseek", {})

    llm = LiteLLMProvider(
        api_key=deepseek_config.get("apiKey") or None,
        api_base=deepseek_config.get("apiBase") or None,
        api_key_1=zhipu_config.get("apiKey"),
        api_base_1=zhipu_config.get("apiBase"),
        default_model="deepseek/deepseek-chat",
        small_model="glm-4-plus",
        embedding_model="embedding-3",
    )

    async def embed_fn(text: str) -> list[float]:
        return await llm.get_embedding(text)

    # Initialize systems
    xmem_store = GraphStore()
    xmem_retriever = xMemoryRetriever(xmem_store, llm)

    # Use dummy storage stats (data already stored)
    results = {
        'xMemory (Neo4j)': {
            'query_results': [],
            'store_time_ms': 0,
            'store_tokens': 0
        },
        'Chroma (Vector DB)': {
            'query_results': [],
            'store_time_ms': 0,
            'store_tokens': 0
        },
        'File Memory (.md)': {
            'query_results': [],
            'store_time_ms': 0,
            'store_tokens': 0
        },
    }

    # Token counters per system
    token_counters = {
        'xMemory (Neo4j)': TokenCounter(),
        'Chroma (Vector DB)': TokenCounter(),
        'File Memory (.md)': TokenCounter(),
    }

    print(f"\nRunning {len(BENCHMARK_QUERIES)} queries against all systems...\n")

    for q in BENCHMARK_QUERIES:
        qid = q['id']
        query = q['query']
        category = q['category']
        keywords = q['ground_truth_keywords']

        print(f"  --- {qid}: {query[:50]}... ---")

        # xMemory
        try:
            m = await retrieve_xmemory(query, xmem_retriever, embed_fn, token_counters['xMemory (Neo4j)'])
            m.query_id = qid
            m.category = category
            m.keyword_hit_rate, m.keyword_hits = compute_keyword_metrics(m.retrieved_text, keywords)
            m.llm_quality_score = rate_by_llm(query, m.retrieved_text, keywords, llm)
            results['xMemory (Neo4j)']['query_results'].append(m)
            print(f"    xMemory: {m.retrieval_time_ms:.1f}ms | kw={m.keyword_hit_rate:.2f} | igpt={compute_igpt(m):.4f}")
        except Exception as e:
            print(f"    xMemory: ERROR — {e}")

        # Chroma
        try:
            m = await retrieve_chroma(query, chroma_db, embed_fn, token_counter=token_counters['Chroma (Vector DB)'])
            m.query_id = qid
            m.category = category
            m.keyword_hit_rate, m.keyword_hits = compute_keyword_metrics(m.retrieved_text, keywords)
            m.llm_quality_score = rate_by_llm(query, m.retrieved_text, keywords, llm)
            results['Chroma (Vector DB)']['query_results'].append(m)
            print(f"    Chroma:  {m.retrieval_time_ms:.1f}ms | kw={m.keyword_hit_rate:.2f} | igpt={compute_igpt(m):.4f}")
        except Exception as e:
            print(f"    Chroma: ERROR — {e}")

        # File Memory
        try:
            m = retrieve_file_memory(query, memory_dir, token_counters['File Memory (.md)'])
            m.query_id = qid
            m.category = category
            m.keyword_hit_rate, m.keyword_hits = compute_keyword_metrics(m.retrieved_text, keywords)
            m.llm_quality_score = rate_by_llm(query, m.retrieved_text, keywords, llm)
            results['File Memory (.md)']['query_results'].append(m)
            print(f"    File:    {m.retrieval_time_ms:.1f}ms | kw={m.keyword_hit_rate:.2f} | igpt={compute_igpt(m):.4f}")
        except Exception as e:
            print(f"    File: ERROR — {e}")

        print()

    # Convert to SystemBenchmarkResult
    final_results = {}
    for sys_name, data in results.items():
        final_results[sys_name] = SystemBenchmarkResult(
            system_name=sys_name,
            store_time_ms=data['store_time_ms'],
            store_tokens=data['store_tokens'],
            query_results=data['query_results']
        )

    # Print comparison table
    print_comparison_table(final_results)

    # Save results
    scripts_dir = SCRIPTS_DIR
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save JSON
    json_path = scripts_dir / "benchmark_results.json"
    save_results(final_results, json_path)

    # Save Markdown
    md_path = scripts_dir / f"benchmark_report_{timestamp}.md"
    save_results_markdown(final_results, md_path)

    print(f"\nResults saved:")
    print(f"  JSON: {json_path}")
    print(f"  Markdown: {md_path}")

    return final_results


async def step_query(storage_stats: dict = None):
    """Step 6: Run queries against all systems.
    
    Args:
        storage_stats: Optional dict with store_time_ms and store_tokens from storage step.
                       If None, will execute storage inline to get accurate stats.
    """
    print("\n" + "=" * 60)
    print("  Step 6: Run Queries (Benchmark)")
    print("=" * 60)

    from nestorbot.xmemory.graph_store import GraphStore
    from nestorbot.xmemory.retriever import xMemoryRetriever
    from nestorbot.providers.llm_provider import LiteLLMProvider

    workspace = Path("d:/A_workspace/nestorbot/.nestorbot/workspace")
    chroma_db = workspace / "base_rag_db" / "chroma.sqlite3"
    memory_dir = workspace / "memory"

    # Load LLM provider
    config_path = Path(__file__).parent.parent / ".nestorbot" / "config.json"
    with open(config_path) as f:
        full_config = json.load(f)
    zhipu_config = full_config.get("providers", {}).get("zhipu", {})
    deepseek_config = full_config.get("providers", {}).get("deepseek", {})

    llm = LiteLLMProvider(
        api_key=deepseek_config.get("apiKey") or None,
        api_base=deepseek_config.get("apiBase") or None,
        api_key_1=zhipu_config.get("apiKey"),
        api_base_1=zhipu_config.get("apiBase"),
        default_model="deepseek/deepseek-chat",
        small_model="glm-4-plus",
        embedding_model="embedding-3",
    )

    async def embed_fn(text: str) -> list[float]:
        return await llm.get_embedding(text)

    # Initialize systems
    xmem_store = GraphStore()
    xmem_retriever = xMemoryRetriever(xmem_store, llm)

    # Get storage stats - use provided or execute inline
    if storage_stats:
        xmemory_store_stats = storage_stats.get('xmemory', {'store_time_ms': 0, 'store_tokens': 0})
        chroma_store_stats = storage_stats.get('chroma', {'store_time_ms': 0, 'store_tokens': 0})
        file_store_stats = storage_stats.get('file_memory', {'store_time_ms': 0, 'store_tokens': 0})
    else:
        # Execute storage inline to get accurate stats
        print("\n[Storage] Running storage step inline to get accurate stats...")
        
        # File Memory
        file_store_stats = await step_store_md()
        file_store_stats = file_store_stats.get('file_memory', {'store_time_ms': 0, 'store_tokens': 0})
        
        # Chroma
        chroma_store_stats = await step_store_chroma()
        chroma_store_stats = chroma_store_stats.get('chroma', {'store_time_ms': 0, 'store_tokens': 0})
        
        # xMemory
        xmemory_store_stats = await step_store_neo4j()
        xmemory_store_stats = xmemory_store_stats.get('xmemory', {'store_time_ms': 0, 'store_tokens': 0})

    results = {
        'xMemory (Neo4j)': {
            'query_results': [],
            'store_time_ms': xmemory_store_stats.get('store_time_ms', 0),
            'store_tokens': xmemory_store_stats.get('store_tokens', 0)
        },
        'Chroma (Vector DB)': {
            'query_results': [],
            'store_time_ms': chroma_store_stats.get('store_time_ms', 0),
            'store_tokens': chroma_store_stats.get('store_tokens', 0)
        },
        'File Memory (.md)': {
            'query_results': [],
            'store_time_ms': file_store_stats.get('store_time_ms', 0),
            'store_tokens': file_store_stats.get('store_tokens', 0)
        },
    }

    # Token counters per system
    token_counters = {
        'xMemory (Neo4j)': TokenCounter(),
        'Chroma (Vector DB)': TokenCounter(),
        'File Memory (.md)': TokenCounter(),
    }

    print(f"\nRunning {len(BENCHMARK_QUERIES)} queries against all systems...\n")

    for q in BENCHMARK_QUERIES:
        qid = q['id']
        query = q['query']
        category = q['category']
        keywords = q['ground_truth_keywords']

        print(f"  --- {qid}: {query[:50]}... ---")

        # xMemory
        try:
            m = await retrieve_xmemory(query, xmem_retriever, embed_fn, token_counters['xMemory (Neo4j)'])
            m.query_id = qid
            m.category = category
            m.keyword_hit_rate, m.keyword_hits = compute_keyword_metrics(m.retrieved_text, keywords)
            m.llm_quality_score = rate_by_llm(query, m.retrieved_text, keywords, llm)
            results['xMemory (Neo4j)']['query_results'].append(m)
            print(f"    xMemory: {m.retrieval_time_ms:.1f}ms | kw={m.keyword_hit_rate:.2f} | igpt={compute_igpt(m):.4f}")
        except Exception as e:
            print(f"    xMemory: ERROR — {e}")

        # Chroma
        try:
            m = await retrieve_chroma(query, chroma_db, embed_fn, token_counter=token_counters['Chroma (Vector DB)'])
            m.query_id = qid
            m.category = category
            m.keyword_hit_rate, m.keyword_hits = compute_keyword_metrics(m.retrieved_text, keywords)
            m.llm_quality_score = rate_by_llm(query, m.retrieved_text, keywords, llm)
            results['Chroma (Vector DB)']['query_results'].append(m)
            print(f"    Chroma:  {m.retrieval_time_ms:.1f}ms | kw={m.keyword_hit_rate:.2f} | igpt={compute_igpt(m):.4f}")
        except Exception as e:
            print(f"    Chroma: ERROR — {e}")

        # File Memory
        try:
            m = retrieve_file_memory(query, memory_dir, token_counters['File Memory (.md)'])
            m.query_id = qid
            m.category = category
            m.keyword_hit_rate, m.keyword_hits = compute_keyword_metrics(m.retrieved_text, keywords)
            m.llm_quality_score = rate_by_llm(query, m.retrieved_text, keywords, llm)
            results['File Memory (.md)']['query_results'].append(m)
            print(f"    File:    {m.retrieval_time_ms:.1f}ms | kw={m.keyword_hit_rate:.2f} | igpt={compute_igpt(m):.4f}")
        except Exception as e:
            print(f"    File: ERROR — {e}")

        print()

    # Convert to SystemBenchmarkResult
    final_results = {}
    for sys_name, data in results.items():
        final_results[sys_name] = SystemBenchmarkResult(
            system_name=sys_name,
            store_time_ms=data['store_time_ms'],
            store_tokens=data['store_tokens'],
            query_results=data['query_results']
        )

    # Print comparison table
    print_comparison_table(final_results)

    # Save results
    scripts_dir = SCRIPTS_DIR
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save JSON
    json_path = scripts_dir / "benchmark_results.json"
    save_results(final_results, json_path)

    # Save Markdown
    md_path = scripts_dir / f"benchmark_report_{timestamp}.md"
    save_results_markdown(final_results, md_path)

    print(f"\nResults saved:")
    print(f"  JSON: {json_path}")
    print(f"  Markdown: {md_path}")

    return final_results


async def step_full():
    """Run full benchmark: clear -> store all -> query."""
    print("\n" + "=" * 60)
    print("  Full Benchmark: Clear + Store All + Query")
    print("=" * 60)

    # Step 1: Clear
    await step_clear()

    # Step 5: Store all
    storage_results = await step_store_all()

    # Step 6: Query (pass storage stats)
    results = await step_query(storage_stats=storage_results)

    return results


def step_results():
    """Display saved results from last run."""
    print("\n" + "=" * 60)
    print("  Displaying Saved Benchmark Results")
    print("=" * 60)

    results_path = SCRIPTS_DIR / "benchmark_results.json"

    results = load_results(results_path)

    if not results:
        print("\nNo saved results found. Run --step full first.")
        return None

    print_comparison_table(results)

    # Show available markdown reports
    md_files = sorted(SCRIPTS_DIR.glob("benchmark_report_*.md"), key=lambda f: f.stat().st_mtime, reverse=True)
    if md_files:
        print(f"\nLatest markdown report: {md_files[0].name}")
        print(f"  Run: cat {md_files[0].name}  # or open in editor")

    return results


async def run_benchmark(step: str = 'full'):
    """Main entry point with phase-based execution."""
    steps = {
        'clear': step_clear,
        'store-md': step_store_md,
        'store-neo4j': step_store_neo4j,
        'store-chroma': step_store_chroma,
        'store-all': step_store_all,
        'query': step_query,
        'query-only': step_query_only,
        'full': step_full,
        'results': lambda: step_results(),
    }

    if step not in steps:
        print(f"\nUnknown step: {step}")
        print(f"Available steps: {', '.join(steps.keys())}")
        return

    if step == 'results':
        steps[step]()
    else:
        await steps[step]()


def main():
    """Main entry point - shows interactive menu if no args provided."""
    # Check if running in interactive terminal
    if sys.stdin.isatty() and len(sys.argv) == 1:
        show_interactive_menu()
    else:
        # Parse arguments for non-interactive use
        parser = argparse.ArgumentParser(
            description='Benchmark memory systems performance comparison',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  python benchmark_memory.py --step clear       # 清空所有数据
  python benchmark_memory.py --step store-md     # 存数据到 File Memory
  python benchmark_memory.py --step store-neo4j  # 存数据到 Neo4j
  python benchmark_memory.py --step store-chroma # 存数据到 Chroma
  python benchmark_memory.py --step store-all    # 存数据到所有系统
  python benchmark_memory.py --step query        # 执行查询测试
  python benchmark_memory.py --step full         # 完整执行全部逻辑
  python benchmark_memory.py --step results      # 显示上次结果
            """
        )
        parser.add_argument(
            '--step', '-s',
            default='full',
            choices=['clear', 'store-md', 'store-neo4j', 'store-chroma', 'store-all', 'query', 'query-only', 'full', 'results'],
            help='Which step to execute (default: full)'
        )
        args = parser.parse_args()

        if args.step == 'results':
            step_results()
        else:
            asyncio.run(run_benchmark(args.step))


def show_interactive_menu():
    """Display interactive menu for step selection."""
    menu = """
╔══════════════════════════════════════════════════════════════════╗
║        nestorbot Memory Systems Benchmark                       ║
║        记忆系统性能对比测试                                      ║
╚══════════════════════════════════════════════════════════════════╝

  1. [clear]       清空所有数据
  2. [store-md]    存数据到 File Memory (.md)
  3. [store-neo4j] 存数据到 Neo4j xMemory
  4. [store-chroma] 存数据到 Chroma (Vector DB)
  5. [store-all]   存数据到所有系统
  6. [query]       执行查询测试
  7. [full]        完整执行 (清空 + 存储 + 查询)
  8. [results]     显示上次结果

  0. [exit]        退出
"""
    print(menu)

    steps_map = {
        '1': ('clear', None),
        '2': ('store-md', None),
        '3': ('store-neo4j', None),
        '4': ('store-chroma', None),
        '5': ('store-all', None),
        '6': ('query', None),
        '7': ('full', None),
        '8': ('results', None),
        '0': ('exit', None),
    }

    while True:
        try:
            choice = input("\n请选择操作 [0-8]: ").strip()

            if choice not in steps_map:
                print("无效选择，请输入 0-8")
                continue

            step, _ = steps_map[choice]

            if step == 'exit':
                print("\n再见!")
                break

            print(f"\n{'='*60}")
            print(f"  执行: {step}")
            print('='*60)

            if step == 'results':
                step_results()
            else:
                asyncio.run(run_benchmark(step))

            input("\n按 Enter 继续...")

        except KeyboardInterrupt:
            print("\n\n已取消")
            break
        except Exception as e:
            print(f"\n错误: {e}")
            input("\n按 Enter 继续...")


if __name__ == "__main__":
    main()
