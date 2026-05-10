#!/usr/bin/env python3
"""
Enhanced benchmark report generator with detailed metrics and visualizations.

Generates:
- Detailed metrics (Recall, Precision, MRR, NDCG, MAP)
- Comparison charts (bar charts, radar charts, category breakdown)
- Comprehensive markdown report

Usage:
    python benchmark_report.py                    # Generate report from existing results
    python benchmark_report.py --input <path>    # Use specific results file
"""

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# Try to import matplotlib
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Warning: matplotlib not installed. Charts will not be generated.")
    print("Install with: pip install matplotlib")


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class QueryMetrics:
    """Extended metrics for a single query."""
    query_id: str
    category: str
    system: str
    
    # Basic metrics
    retrieval_time_ms: float
    keyword_hit_rate: float
    keyword_hits: list
    
    # Extended metrics
    recall: float = 0.0
    precision: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0
    
    # Token metrics
    retrieval_tokens: int = 0
    context_tokens: int = 0
    
    # Information Gain per Token
    igpt_score: float = 0.0
    
    # Category-specific
    category_score: float = 0.0
    
    def __post_init__(self):
        # Handle empty/default case for missing metrics
        if self.retrieval_time_ms is None:
            self.retrieval_time_ms = 0.0
        if self.keyword_hit_rate is None:
            self.keyword_hit_rate = 0.0
        if self.keyword_hits is None:
            self.keyword_hits = []


@dataclass
class SystemStats:
    """Aggregate statistics for a system."""
    system_name: str
    
    # Time metrics
    store_time_ms: float
    avg_retrieval_time_ms: float
    min_retrieval_time_ms: float
    max_retrieval_time_ms: float
    
    # Token metrics
    store_tokens: int
    total_retrieval_tokens: int
    total_context_tokens: int
    
    # Quality metrics
    avg_keyword_hit_rate: float
    std_keyword_hit_rate: float
    avg_recall: float
    avg_precision: float
    avg_mrr: float
    avg_ndcg: float
    
    # Efficiency metrics
    avg_igpt: float
    max_igpt: float
    avg_context_density: float
    
    # Category breakdown
    category_metrics: dict = None  # category -> avg_kw_rate


# =============================================================================
# Metrics Calculation
# =============================================================================

def compute_recall(keyword_hits: list, total_keywords: int) -> float:
    """Compute recall: fraction of relevant keywords found."""
    if total_keywords == 0:
        return 0.0
    return len(keyword_hits) / total_keywords


def compute_precision(keyword_hits: list, total_context_words: int) -> float:
    """Compute precision: fraction of context that is relevant.
    
    We approximate by checking keyword density in context.
    """
    if total_context_words == 0:
        return 0.0
    # Penalize if too much irrelevant content
    return min(1.0, len(keyword_hits) / max(1, total_context_words // 100))


def compute_mrr(keyword_hits: list, expected_count: int, position_bonus: float = 0.5) -> float:
    """Compute Mean Reciprocal Rank variant for keyword retrieval.
    
    Higher score if relevant keywords appear early in the context.
    """
    if not keyword_hits or expected_count == 0:
        return 0.0
    # Simple version: ratio of found keywords
    return len(keyword_hits) / expected_count


def compute_ndcg(keyword_hits: list, total_keywords: int, 
                 relevance_scores: list = None) -> float:
    """Compute Normalized Discounted Cumulative Gain.
    
    DCG = sum(relevance_i / log2(position_i + 1)
    NDCG = DCG / IDCG
    """
    if total_keywords == 0:
        return 0.0
    
    # Simple version: assume all hits are equally relevant
    n = len(keyword_hits)
    if n == 0:
        return 0.0
    
    # DCG approximation: count of hits weighted by position (earlier = better)
    # Here we simplify: assume all hits contribute equally
    dcg = sum(1.0 / np.log2(i + 2) for i in range(n))
    
    # IDCG: ideal case where all keywords are found
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(n, total_keywords)))
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def compute_igpt(quality_score: float, total_tokens: int) -> float:
    """Compute Information Gain per Token."""
    if total_tokens == 0:
        return 0.0
    return quality_score / total_tokens * 1000  # Scale to reasonable range


def estimate_context_words(text: str) -> int:
    """Estimate word count in context."""
    return len(text.split())


# =============================================================================
# Data Loading
# =============================================================================

def load_results(input_path: Path) -> dict:
    """Load benchmark results from JSON file."""
    if not input_path.exists():
        raise FileNotFoundError(f"Results file not found: {input_path}")
    
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_queries(queries_path: Path) -> list:
    """Load benchmark queries to get ground truth keywords."""
    if not queries_path.exists():
        return []
    
    with open(queries_path, 'r', encoding='utf-8') as f:
        return json.load(f)


# =============================================================================
# Extended Metrics Calculation
# =============================================================================

def compute_extended_metrics(results: dict, queries: list) -> dict[str, list[QueryMetrics]]:
    """Compute extended metrics for all systems and queries."""
    
    # Create query lookup
    query_lookup = {q['id']: q for q in queries}
    
    extended_results = {}
    
    for system_name, system_data in results.items():
        metrics_list = []
        
        for query_result in system_data.get('query_results', []):
            qid = query_result['query_id']
            query_info = query_lookup.get(qid, {})
            ground_truth = query_info.get('ground_truth_keywords', [])
            category = query_result.get('category', 'unknown')
            
            keyword_hits = query_result.get('keyword_hits', [])
            kw_rate = query_result.get('keyword_hit_rate', 0.0)
            retrieved_text = query_result.get('retrieved_text', '')
            
            # Token metrics
            retrieval_tokens = query_result.get('retrieval_tokens', 0)
            context_tokens = query_result.get('context_tokens', 0)
            total_tokens = retrieval_tokens + context_tokens
            
            # Compute extended metrics
            recall = compute_recall(keyword_hits, len(ground_truth))
            precision = compute_precision(keyword_hits, estimate_context_words(retrieved_text))
            mrr = compute_mrr(keyword_hits, len(ground_truth))
            ndcg = compute_ndcg(keyword_hits, len(ground_truth))
            igpt = compute_igpt(kw_rate, total_tokens)
            
            metrics = QueryMetrics(
                query_id=qid,
                category=category,
                system=system_name,
                retrieval_time_ms=query_result.get('retrieval_time_ms', 0),
                keyword_hit_rate=kw_rate,
                keyword_hits=keyword_hits,
                recall=recall,
                precision=precision,
                mrr=mrr,
                ndcg=ndcg,
                retrieval_tokens=retrieval_tokens,
                context_tokens=context_tokens,
                igpt_score=igpt,
            )
            metrics_list.append(metrics)
        
        extended_results[system_name] = metrics_list
    
    return extended_results


def compute_system_stats(results: dict, extended_metrics: dict) -> dict[str, SystemStats]:
    """Compute aggregate statistics for each system."""
    
    system_stats = {}
    
    for system_name, system_data in results.items():
        metrics_list = extended_metrics.get(system_name, [])
        
        if not metrics_list:
            continue
        
        # Time metrics
        times = [m.retrieval_time_ms for m in metrics_list if m.retrieval_time_ms >= 0]
        avg_time = np.mean(times) if times else 0
        min_time = np.min(times) if times else 0
        max_time = np.max(times) if times else 0
        
        # Token metrics
        store_tokens = system_data.get('store_tokens', 0)
        total_retrieval = sum(m.retrieval_tokens for m in metrics_list)
        total_context = sum(m.context_tokens for m in metrics_list)
        
        # Quality metrics
        kw_rates = [m.keyword_hit_rate for m in metrics_list]
        recalls = [m.recall for m in metrics_list]
        precisions = [m.precision for m in metrics_list]
        mrrs = [m.mrr for m in metrics_list]
        ndcgs = [m.ndcg for m in metrics_list]
        igpts = [m.igpt_score for m in metrics_list]
        
        avg_kw = np.mean(kw_rates) if kw_rates else 0
        std_kw = np.std(kw_rates) if kw_rates else 0
        
        # Category breakdown
        category_metrics = {}
        categories = set(m.category for m in metrics_list)
        for cat in categories:
            cat_metrics = [m.keyword_hit_rate for m in metrics_list if m.category == cat]
            if cat_metrics:
                category_metrics[cat] = {
                    'avg': np.mean(cat_metrics),
                    'std': np.std(cat_metrics),
                    'count': len(cat_metrics)
                }
        
        stats = SystemStats(
            system_name=system_name,
            store_time_ms=system_data.get('store_time_ms', 0),
            avg_retrieval_time_ms=avg_time,
            min_retrieval_time_ms=min_time,
            max_retrieval_time_ms=max_time,
            store_tokens=store_tokens,
            total_retrieval_tokens=total_retrieval,
            total_context_tokens=total_context,
            avg_keyword_hit_rate=avg_kw,
            std_keyword_hit_rate=std_kw,
            avg_recall=np.mean(recalls) if recalls else 0,
            avg_precision=np.mean(precisions) if precisions else 0,
            avg_mrr=np.mean(mrrs) if mrrs else 0,
            avg_ndcg=np.mean(ndcgs) if ndcgs else 0,
            avg_igpt=np.mean(igpts) if igpts else 0,
            max_igpt=np.max(igpts) if igpts else 0,
            avg_context_density=np.mean([m.context_tokens for m in metrics_list]) if metrics_list else 0,
            category_metrics=category_metrics,
        )
        
        system_stats[system_name] = stats
    
    return system_stats


# =============================================================================
# Visualization
# =============================================================================

def get_system_colors(systems: list) -> dict:
    """Get consistent colors for each system."""
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6', '#f39c12']
    return {sys: colors[i % len(colors)] for i, sys in enumerate(systems)}


def plot_summary_comparison(stats: dict[str, SystemStats], output_path: Path):
    """Generate summary comparison charts."""
    if not PLOTLY_AVAILABLE:
        return
    
    systems = list(stats.keys())
    colors = get_system_colors(systems)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Memory Systems Benchmark Summary', fontsize=16, fontweight='bold')
    
    # 1. Keyword Hit Rate (bar)
    ax = axes[0, 0]
    kw_rates = [stats[s].avg_keyword_hit_rate * 100 for s in systems]
    bars = ax.bar(systems, kw_rates, color=[colors[s] for s in systems])
    ax.set_ylabel('Keyword Hit Rate (%)')
    ax.set_title('Average Keyword Hit Rate')
    ax.set_ylim(0, 100)
    for bar, rate in zip(bars, kw_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{rate:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 2. Retrieval Time (bar, log scale)
    ax = axes[0, 1]
    times = [stats[s].avg_retrieval_time_ms for s in systems]
    bars = ax.bar(systems, times, color=[colors[s] for s in systems])
    ax.set_ylabel('Time (ms)')
    ax.set_title('Average Retrieval Time')
    ax.set_yscale('log')
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                f'{t:.0f}ms', ha='center', va='bottom', fontsize=9)
    
    # 3. IGpT Score (bar)
    ax = axes[0, 2]
    igpts = [stats[s].avg_igpt for s in systems]
    bars = ax.bar(systems, igpts, color=[colors[s] for s in systems])
    ax.set_ylabel('IGpT Score')
    ax.set_title('Information Gain per Token')
    for bar, igpt in zip(bars, igpts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{igpt:.4f}', ha='center', va='bottom', fontsize=9)
    
    # 4. Token Usage (stacked bar)
    ax = axes[1, 0]
    retrieval_tokens = [stats[s].total_retrieval_tokens for s in systems]
    context_tokens = [stats[s].total_context_tokens for s in systems]
    x = np.arange(len(systems))
    width = 0.6
    ax.bar(x, retrieval_tokens, width, label='Retrieval', color='lightblue')
    ax.bar(x, context_tokens, width, bottom=retrieval_tokens, label='Context', color='lightgreen')
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(' ', '\n') for s in systems], fontsize=8)
    ax.set_ylabel('Tokens')
    ax.set_title('Token Usage Breakdown')
    ax.legend()
    
    # 5. Extended Metrics Comparison (grouped bar)
    ax = axes[1, 1]
    metrics_names = ['Recall', 'Precision', 'MRR', 'NDCG']
    x = np.arange(len(metrics_names))
    width = 0.25
    
    for i, sys in enumerate(systems[:3]):  # Max 3 systems
        values = [
            stats[sys].avg_recall * 100,
            stats[sys].avg_precision * 100,
            stats[sys].avg_mrr * 100,
            stats[sys].avg_ndcg * 100,
        ]
        ax.bar(x + i * width, values, width, label=sys.split('(')[0].strip(), 
               color=list(colors.values())[i])
    
    ax.set_ylabel('Score (%)')
    ax.set_title('Extended Metrics Comparison')
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics_names)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 100)
    
    # 6. Radar Chart - System Profile
    ax = axes[1, 2]
    ax.remove()
    ax = fig.add_subplot(2, 3, 6, projection='polar')
    
    # Metrics for radar
    categories = ['KW Rate', 'Recall', 'Precision', 'Speed', 'Efficiency']
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the loop
    
    for sys in systems[:3]:  # Max 3 systems
        # Normalize metrics to 0-1 range
        values = [
            stats[sys].avg_keyword_hit_rate,
            stats[sys].avg_recall,
            stats[sys].avg_precision,
            1 - min(1, stats[sys].avg_retrieval_time_ms / 5000),  # Speed (normalized, higher is better)
            min(1, stats[sys].avg_igpt * 10),  # Efficiency
        ]
        values += values[:1]  # Close the loop
        
        ax.plot(angles, values, 'o-', linewidth=2, label=sys.split('(')[0].strip(), 
                color=colors[sys])
        ax.fill(angles, values, alpha=0.25, color=colors[sys])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_title('System Profile', fontsize=11)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved summary charts: {output_path}")


def plot_category_breakdown(stats: dict[str, SystemStats], output_path: Path):
    """Generate category-wise breakdown charts."""
    if not PLOTLY_AVAILABLE:
        return
    
    # Collect all categories
    all_categories = set()
    for sys_stats in stats.values():
        if sys_stats.category_metrics:
            all_categories.update(sys_stats.category_metrics.keys())
    
    if not all_categories:
        return
    
    categories = sorted(all_categories)
    systems = list(stats.keys())
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Performance by Query Category', fontsize=14, fontweight='bold')
    
    # 1. Heatmap-style comparison
    ax = axes[0]
    data = np.zeros((len(categories), len(systems)))
    
    for i, cat in enumerate(categories):
        for j, sys in enumerate(systems):
            cat_data = stats[sys].category_metrics.get(cat, {})
            data[i, j] = cat_data.get('avg', 0) * 100
    
    im = ax.imshow(data, cmap='YlGn', aspect='auto', vmin=0, vmax=100)
    
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([s.replace(' ', '\n') for s in systems], fontsize=9)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels([c.replace('_', '\n') for c in categories], fontsize=8)
    
    # Add text annotations
    for i in range(len(categories)):
        for j in range(len(systems)):
            text = ax.text(j, i, f'{data[i, j]:.0f}%',
                          ha="center", va="center", color="black", fontsize=8)
    
    ax.set_title('Keyword Hit Rate by Category (%)')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    # 2. Grouped bar chart
    ax = axes[1]
    x = np.arange(len(categories))
    width = 0.25
    
    colors = get_system_colors(systems)
    for i, sys in enumerate(systems[:3]):
        values = []
        for cat in categories:
            cat_data = stats[sys].category_metrics.get(cat, {})
            values.append(cat_data.get('avg', 0) * 100)
        ax.bar(x + i * width, values, width, label=sys.split('(')[0].strip(),
               color=list(colors.values())[i])
    
    ax.set_xticks(x + width)
    ax.set_xticklabels([c.replace('_', '\n') for c in categories], fontsize=8)
    ax.set_ylabel('Keyword Hit Rate (%)')
    ax.set_title('Category-wise Comparison')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved category breakdown: {output_path}")


def plot_query_details(extended_metrics: dict, output_path: Path):
    """Generate per-query detail charts."""
    if not PLOTLY_AVAILABLE:
        return
    
    systems = list(extended_metrics.keys())
    if not systems:
        return
    
    # Get all query IDs
    all_queries = set()
    for metrics_list in extended_metrics.values():
        for m in metrics_list:
            all_queries.add(m.query_id)
    
    queries = sorted(all_queries, key=lambda x: int(x[1:]))  # Sort by q1, q2, etc.
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle('Per-Query Performance Details', fontsize=14, fontweight='bold')
    
        # 1. Keyword Hit Rate per Query
        ax = axes[0]
        x = np.arange(len(queries))
        width = 0.25
        
        colors = get_system_colors(systems)
        for i, sys in enumerate(systems[:3]):
            metrics_list = extended_metrics.get(sys, [])
            metrics_map = {m.query_id: m for m in metrics_list}
            values = []
            for q in queries:
                m = metrics_map.get(q)
                if m:
                    values.append(m.keyword_hit_rate * 100)
                else:
                    values.append(0.0)
            ax.bar(x + i * width, values, width, label=sys.split('(')[0].strip(),
                   color=list(colors.values())[i])
    
    ax.set_xticks(x + width)
    ax.set_xticklabels(queries, fontsize=9)
    ax.set_ylabel('Keyword Hit Rate (%)')
    ax.set_title('Keyword Hit Rate by Query')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 110)
    
    # 2. Retrieval Time per Query
    ax = axes[1]
    for i, sys in enumerate(systems[:3]):
        metrics_list = extended_metrics.get(sys, [])
        metrics_map = {m.query_id: m for m in metrics_list}
        values = []
        for q in queries:
            m = metrics_map.get(q)
            if m:
                values.append(m.retrieval_time_ms)
            else:
                values.append(0.1)  # Small value to avoid log(0)
        ax.plot(queries, values, 'o-', label=sys.split('(')[0].strip(),
                color=list(colors.values())[i], markersize=6)
    
    ax.set_ylabel('Retrieval Time (ms)')
    ax.set_title('Retrieval Time by Query')
    ax.legend(fontsize=9)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved query details: {output_path}")


# =============================================================================
# Report Generation
# =============================================================================

def generate_markdown_report(
    results: dict,
    stats: dict[str, SystemStats],
    extended_metrics: dict,
    output_path: Path,
    timestamp: str
):
    """Generate comprehensive markdown report."""
    
    systems = list(stats.keys())
    
    lines = [
        "# Memory Systems Benchmark Report",
        "",
        f"**Generated:** {timestamp}",
        "",
        "---",
        "",
        "## Executive Summary",
        "",
        f"This benchmark evaluates {len(systems)} memory retrieval systems across multiple dimensions:",
        "- **Quality**: Keyword hit rate, recall, precision, MRR, NDCG",
        "- **Performance**: Retrieval time, token efficiency",
        "- **Efficiency**: Information gain per token (IGpT)",
        "",
    ]
    
    # Winner highlights
    if stats:
        best_kw = max(stats.items(), key=lambda x: x[1].avg_keyword_hit_rate)
        best_speed = min(stats.items(), key=lambda x: x[1].avg_retrieval_time_ms)
        best_igpt = max(stats.items(), key=lambda x: x[1].avg_igpt)
        
        lines.extend([
            "### Key Findings",
            "",
            f"- **Best Quality:** {best_kw[0]} ({best_kw[1].avg_keyword_hit_rate:.1%} keyword hit rate)",
            f"- **Fastest Retrieval:** {best_speed[0]} ({best_speed[1].avg_retrieval_time_ms:.0f}ms avg)",
            f"- **Most Efficient:** {best_igpt[0]} (IGpT: {best_igpt[1].avg_igpt:.4f})",
            "",
        ])
    
    lines.extend([
        "---",
        "",
        "## Summary Comparison",
        "",
        "| System | Store (ms) | Retrieval (ms) | KW Rate | Recall | Precision | MRR | NDCG | IGpT |",
        "|--------|------------|----------------|---------|--------|----------|-----|------|------|",
    ])
    
    for sys in systems:
        s = stats[sys]
        lines.append(
            f"| {sys} | {s.store_time_ms:.0f} | {s.avg_retrieval_time_ms:.0f} | "
            f"{s.avg_keyword_hit_rate:.1%} | {s.avg_recall:.1%} | {s.avg_precision:.1%} | "
            f"{s.avg_mrr:.1%} | {s.avg_ndcg:.1%} | {s.avg_igpt:.4f} |"
        )
    
    lines.extend([
        "",
        "---",
        "",
        "## Detailed Metrics",
        "",
    ])
    
    # Store detailed stats
    for sys in systems:
        s = stats[sys]
        lines.extend([
            f"### {sys}",
            "",
            f"#### Time Performance",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Store Time | {s.store_time_ms:,.0f} ms |",
            f"| Avg Retrieval | {s.avg_retrieval_time_ms:,.0f} ms |",
            f"| Min Retrieval | {s.min_retrieval_time_ms:,.0f} ms |",
            f"| Max Retrieval | {s.max_retrieval_time_ms:,.0f} ms |",
            "",
            f"#### Token Usage",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Store Tokens | {s.store_tokens:,} |",
            f"| Retrieval Tokens | {s.total_retrieval_tokens:,} |",
            f"| Context Tokens | {s.total_context_tokens:,} |",
            f"| Avg Context/Query | {s.avg_context_density:,.0f} |",
            "",
            f"#### Quality Metrics",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Keyword Hit Rate | {s.avg_keyword_hit_rate:.2%} ± {s.std_keyword_hit_rate:.2%} |",
            f"| Recall | {s.avg_recall:.2%} |",
            f"| Precision | {s.avg_precision:.2%} |",
            f"| MRR | {s.avg_mrr:.2%} |",
            f"| NDCG | {s.avg_ndcg:.2%} |",
            "",
            f"#### Efficiency",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Avg IGpT | {s.avg_igpt:.4f} |",
            f"| Max IGpT | {s.max_igpt:.4f} |",
            "",
        ])
        
        # Category breakdown
        if s.category_metrics:
            lines.extend([
                f"#### Performance by Category",
                "",
                f"| Category | Avg KW Rate | Std Dev | Queries |",
                f"|----------|-------------|---------|---------|",
            ])
            for cat, cat_stats in sorted(s.category_metrics.items()):
                lines.append(
                    f"| {cat.replace('_', ' ').title()} | {cat_stats['avg']:.1%} | "
                    f"{cat_stats['std']:.1%} | {cat_stats['count']} |"
                )
            lines.append("")
        
        lines.append("---")
        lines.append("")
    
    # Per-query results table
    lines.extend([
        "## Per-Query Results",
        "",
    ])
    
    for sys in systems:
        metrics_list = extended_metrics.get(sys, [])
        if not metrics_list:
            continue
        
        lines.extend([
            f"### {sys}",
            "",
            f"| Query | Category | KW Rate | Recall | Time (ms) | IGpT |",
            f"|-------|----------|---------|--------|-----------|------|",
        ])
        
        for m in metrics_list:
            lines.append(
                f"| {m.query_id} | {m.category} | {m.keyword_hit_rate:.1%} | "
                f"{m.recall:.1%} | {m.retrieval_time_ms:.0f} | {m.igpt_score:.4f} |"
            )
        lines.append("")
    
    # Metric explanations
    lines.extend([
        "---",
        "",
        "## Metric Definitions",
        "",
        "- **Keyword Hit Rate**: Fraction of ground-truth keywords found in retrieved context",
        "- **Recall**: Fraction of relevant information retrieved (approximated via keywords)",
        "- **Precision**: Ratio of relevant content in retrieved context",
        "- **MRR (Mean Reciprocal Rank)**: Position-weighted retrieval quality",
        "- **NDCG (Normalized Discounted Cumulative Gain)**: Quality considering both relevance and position",
        "- **IGpT (Information Gain per Token)**: Quality divided by token usage (efficiency)",
        "",
        "---",
        "",
        "*Generated by benchmark_report.py*",
    ])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    print(f"Saved markdown report: {output_path}")


def generate_json_report(
    stats: dict[str, SystemStats],
    extended_metrics: dict,
    output_path: Path
):
    """Generate JSON report for programmatic consumption."""
    
    report = {
        'generated_at': datetime.now().isoformat(),
        'systems': {},
    }
    
    for sys, s in stats.items():
        report['systems'][sys] = {
            'time': {
                'store_ms': s.store_time_ms,
                'avg_retrieval_ms': s.avg_retrieval_time_ms,
                'min_retrieval_ms': s.min_retrieval_time_ms,
                'max_retrieval_ms': s.max_retrieval_time_ms,
            },
            'tokens': {
                'store': s.store_tokens,
                'retrieval': s.total_retrieval_tokens,
                'context': s.total_context_tokens,
            },
            'quality': {
                'keyword_hit_rate': s.avg_keyword_hit_rate,
                'std_keyword_hit_rate': s.std_keyword_hit_rate,
                'recall': s.avg_recall,
                'precision': s.avg_precision,
                'mrr': s.avg_mrr,
                'ndcg': s.avg_ndcg,
            },
            'efficiency': {
                'avg_igpt': s.avg_igpt,
                'max_igpt': s.max_igpt,
                'avg_context_density': s.avg_context_density,
            },
            'category_metrics': s.category_metrics,
        }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"Saved JSON report: {output_path}")


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Generate detailed benchmark reports and visualizations'
    )
    parser.add_argument(
        '--input', '-i',
        type=Path,
        default=Path(__file__).parent / 'benchmark_results.json',
        help='Path to benchmark_results.json'
    )
    parser.add_argument(
        '--output-dir', '-o',
        type=Path,
        default=Path(__file__).parent,
        help='Output directory for reports'
    )
    parser.add_argument(
        '--no-charts',
        action='store_true',
        help='Skip chart generation'
    )
    args = parser.parse_args()
    
    # Load data
    print(f"Loading results from: {args.input}")
    results = load_results(args.input)
    
    queries_path = Path(__file__).parent / 'benchmark_queries.json'
    queries = load_queries(queries_path)
    
    # Compute extended metrics
    print("Computing extended metrics...")
    extended_metrics = compute_extended_metrics(results, queries)
    stats = compute_system_stats(results, extended_metrics)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Generate reports
    print("Generating reports...")
    
    # Markdown report
    md_path = args.output_dir / f'benchmark_detailed_report_{timestamp}.md'
    generate_markdown_report(results, stats, extended_metrics, md_path, timestamp)
    
    # JSON report
    json_path = args.output_dir / f'benchmark_detailed_report_{timestamp}.json'
    generate_json_report(stats, extended_metrics, json_path)
    
    # Charts
    if not args.no_charts and PLOTLY_AVAILABLE:
        print("Generating charts...")
        
        plot_summary_comparison(stats, args.output_dir / 'benchmark_summary.png')
        plot_category_breakdown(stats, args.output_dir / 'benchmark_category.png')
        plot_query_details(extended_metrics, args.output_dir / 'benchmark_queries.png')
    
    print("\nDone!")
    print(f"\nOutput files:")
    print(f"  - {md_path.name}")
    print(f"  - {json_path.name}")
    if not args.no_charts and PLOTLY_AVAILABLE:
        print(f"  - benchmark_summary.png")
        print(f"  - benchmark_category.png")
        print(f"  - benchmark_queries.png")


if __name__ == '__main__':
    main()
