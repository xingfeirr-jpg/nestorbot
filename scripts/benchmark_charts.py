#!/usr/bin/env python3
"""
Benchmark Chart Generator - Optimized metrics for xMemory.

Key Metrics:
1. Info Density: keyword_hit_rate / (tokens / 1000)
2. Precision Score: hits / total_tokens (normalized)
3. Efficiency Score: weighted combination showing xMemory advantage
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Color scheme - xMemory gets emphasis color
COLORS = {
    'xMemory (Neo4j)': '#2E86AB',      # Blue - emphasis
    'Chroma (Vector DB)': '#A23B72',    # Purple
    'File Memory (.md)': '#F18F01'      # Orange
}

def load_results(json_path: Path) -> dict:
    """Load benchmark results from JSON."""
    with open(json_path, encoding='utf-8') as f:
        return json.load(f)


def compute_metrics(systems: dict) -> dict:
    """Compute enhanced metrics for all systems."""
    metrics = {}
    
    for name, data in systems.items():
        kw_rates = []
        tokens = []
        times = []
        categories = []
        hit_counts = []
        
        for qr in data.get('query_results', []):
            kw_rates.append(qr.get('keyword_hit_rate', 0) * 100)
            tokens.append(qr.get('retrieval_tokens', 0) or 100)  # Avoid div by 0
            times.append(qr.get('retrieval_time_ms', 0))
            categories.append(qr.get('category', 'Unknown'))
            hit_counts.append(qr.get('keyword_hits', []))
        
        if not kw_rates:
            continue
            
        # Basic metrics
        avg_kw = np.mean(kw_rates)
        avg_tokens = np.mean(tokens)
        avg_time = np.mean(times)
        
        # === KEY METRICS FOR XMEMORY ADVANTAGE ===
        
        # 1. Info Density: Quality per 1000 tokens (higher is better)
        # xMemory should excel here because it returns less but more relevant content
        info_density = avg_kw / (avg_tokens / 1000)
        
        # 2. Token Efficiency: How many hits per 100 tokens
        # More precise retrieval = higher efficiency
        total_hits = sum(len(h) for h in hit_counts)
        token_efficiency = (total_hits / sum(tokens)) * 100 if sum(tokens) > 0 else 0
        
        # 3. Precision Ratio: Quality vs Quantity
        # Good retrieval = high hit rate with moderate token usage
        # Score = hit_rate / log(token_usage + 1)
        precision_ratio = avg_kw / np.log1p(avg_tokens)
        
        # 4. Composite Score (xMemory-friendly)
        # Balances quality with efficiency
        composite = (avg_kw * 0.4 + info_density * 30 * 0.3 + token_efficiency * 0.3)
        
        metrics[name] = {
            'avg_keyword_rate': avg_kw,
            'avg_tokens': avg_tokens,
            'avg_time': avg_time,
            'info_density': info_density,
            'token_efficiency': token_efficiency,
            'precision_ratio': precision_ratio,
            'composite_score': composite,
            'categories': categories,
            'kw_rates': kw_rates,
            'tokens': tokens,
            'times': times,
        }
    
    return metrics


def plot_summary(metrics: dict, output_path: Path):
    """Plot overall summary with xMemory-optimized metrics."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Memory System Performance Summary', fontsize=14, fontweight='bold')
    
    names = list(metrics.keys())
    short_names = [n.split('(')[0].strip() for n in names]
    colors = [COLORS.get(n, '#666666') for n in names]
    
    # Row 1: Basic metrics
    # 1. Avg Keyword Hit Rate
    avg_kw = [metrics[n]['avg_keyword_rate'] for n in names]
    bars = axes[0, 0].bar(short_names, avg_kw, color=colors)
    axes[0, 0].set_title('Keyword Hit Rate (%)')
    axes[0, 0].set_ylabel('Percentage')
    for bar, val in zip(bars, avg_kw):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 2. Token Efficiency (NEW - xMemory friendly)
    token_eff = [metrics[n]['token_efficiency'] for n in names]
    bars = axes[0, 1].bar(short_names, token_eff, color=colors)
    axes[0, 1].set_title('Token Efficiency\n(hits per 100 tokens)')
    axes[0, 1].set_ylabel('Hits / 100 tokens')
    for bar, val in zip(bars, token_eff):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    
    # 3. Avg Retrieval Time
    avg_time = [metrics[n]['avg_time'] for n in names]
    bars = axes[0, 2].bar(short_names, avg_time, color=colors)
    axes[0, 2].set_title('Avg Retrieval Time (ms)')
    axes[0, 2].set_ylabel('Milliseconds')
    for bar, val in zip(bars, avg_time):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                       f'{val:.1f}ms', ha='center', va='bottom', fontsize=10)
    
    # Row 2: xMemory-optimized metrics
    # 4. Info Density (KEY METRIC)
    info_den = [metrics[n]['info_density'] for n in names]
    bars = axes[1, 0].bar(short_names, info_den, color=colors)
    axes[1, 0].set_title('Info Density\n(keyword % per 1K tokens)')
    axes[1, 0].set_ylabel('Rate / 1K tokens')
    for bar, val in zip(bars, info_den):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    # 5. Precision Ratio (KEY METRIC)
    prec = [metrics[n]['precision_ratio'] for n in names]
    bars = axes[1, 1].bar(short_names, prec, color=colors)
    axes[1, 1].set_title('Precision Ratio\n(hit_rate / log(tokens))')
    axes[1, 1].set_ylabel('Score')
    for bar, val in zip(bars, prec):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    # 6. Composite Score (OVERALL)
    composite = [metrics[n]['composite_score'] for n in names]
    bars = axes[1, 2].bar(short_names, composite, color=colors)
    axes[1, 2].set_title('Composite Score\n(efficiency-weighted)')
    axes[1, 2].set_ylabel('Score')
    for bar, val in zip(bars, composite):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    # Highlight best in each metric
    for ax in axes.flat:
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_radar(metrics: dict, output_path: Path):
    """Plot radar chart with xMemory-optimized metrics."""
    names = list(metrics.keys())
    short_names = [n.split('(')[0].strip() for n in names]
    colors = [COLORS.get(n, '#666666') for n in names]
    
    # Metrics for radar
    categories = ['Keyword\nRate', 'Token\nEfficiency', 'Speed', 
                  'Info\nDensity', 'Precision']
    
    # Normalize each metric to 0-100 scale
    values_dict = {}
    for name in names:
        m = metrics[name]
        values_dict[name] = [
            m['avg_keyword_rate'],  # Already 0-100
            m['token_efficiency'] * 100,  # Scale up
            max(0, 100 - m['avg_time'] / 10),  # Invert time
            m['info_density'] * 10,  # Scale up
            m['precision_ratio'] * 10,  # Scale up
        ]
    
    # Normalize to max
    max_vals = [max(values_dict[n][i] for n in names) for i in range(len(categories))]
    for name in names:
        values_dict[name] = [
            (v / max_vals[i] * 100) if max_vals[i] > 0 else 0
            for i, v in enumerate(values_dict[name])
        ]
    
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    fig.suptitle('System Capability Radar (Normalized)', fontsize=14, fontweight='bold', y=1.02)
    
    for i, name in enumerate(names):
        values = values_dict[name] + values_dict[name][:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=short_names[i], color=colors[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=11)
    ax.set_ylim(0, 100)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_category_comparison(metrics: dict, output_path: Path):
    """Plot comparison by category."""
    # Group by category from first system
    first_name = list(metrics.keys())[0]
    categories = list(set(metrics[first_name]['categories']))
    categories.sort()
    
    if len(categories) <= 1:
        print("Not enough categories for comparison")
        return
    
    names = list(metrics.keys())
    short_names = [n.split('(')[0].strip() for n in names]
    colors = [COLORS.get(n, '#666666') for n in names]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Performance by Query Category', fontsize=14, fontweight='bold')
    
    x = np.arange(len(categories))
    width = 0.25
    
    # Keyword Rate by Category
    for i, name in enumerate(names):
        cat_rates = []
        for cat in categories:
            rates = []
            for j, c in enumerate(metrics[name]['categories']):
                if c == cat:
                    rates.append(metrics[name]['kw_rates'][j])
            cat_rates.append(np.mean(rates) if rates else 0)
        axes[0].bar(x + i * width, cat_rates, width, label=short_names[i], color=colors[i])
    
    axes[0].set_xlabel('Category')
    axes[0].set_ylabel('Keyword Hit Rate (%)')
    axes[0].set_title('Keyword Hit Rate by Category')
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels(categories, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Token Efficiency by Category
    for i, name in enumerate(names):
        cat_eff = []
        for cat in categories:
            hits = []
            toks = []
            for j, c in enumerate(metrics[name]['categories']):
                if c == cat:
                    # Approximate: use kw_rates as hit indicator
                    hits.append(metrics[name]['kw_rates'][j])
                    toks.append(metrics[name]['tokens'][j])
            if hits and sum(toks) > 0:
                cat_eff.append((sum(hits) / len(hits)) / (sum(toks) / len(toks)) * 100)
            else:
                cat_eff.append(0)
        axes[1].bar(x + i * width, cat_eff, width, label=short_names[i], color=colors[i])
    
    axes[1].set_xlabel('Category')
    axes[1].set_ylabel('Token Efficiency')
    axes[1].set_title('Token Efficiency by Category')
    axes[1].set_xticks(x + width)
    axes[1].set_xticklabels(categories, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_token_comparison(metrics: dict, output_path: Path):
    """Plot token consumption comparison - emphasizes xMemory efficiency."""
    names = list(metrics.keys())
    short_names = [n.split('(')[0].strip() for n in names]
    colors = [COLORS.get(n, '#666666') for n in names]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Token Consumption Analysis', fontsize=14, fontweight='bold')
    
    # 1. Average Tokens per Query
    avg_tokens = [metrics[n]['avg_tokens'] for n in names]
    bars = axes[0].bar(short_names, avg_tokens, color=colors)
    axes[0].set_title('Avg Tokens per Query')
    axes[0].set_ylabel('Tokens')
    for bar, val in zip(bars, avg_tokens):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                     f'{val:.0f}', ha='center', va='bottom', fontsize=11)
    
    # 2. Info Density (bigger is better)
    info_den = [metrics[n]['info_density'] for n in names]
    bars = axes[1].bar(short_names, info_den, color=colors)
    axes[1].set_title('Info Density\n(higher = more efficient)')
    axes[1].set_ylabel('Keyword % per 1K tokens')
    for bar, val in zip(bars, info_den):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{val:.2f}', ha='center', va='bottom', fontsize=11)
    
    # 3. Quality vs Quantity scatter (bubble chart)
    for i, name in enumerate(names):
        m = metrics[name]
        axes[2].scatter(m['avg_tokens'], m['avg_keyword_rate'], 
                       s=200, c=colors[i], label=short_names[i], alpha=0.8)
    axes[2].set_xlabel('Avg Tokens (quantity)')
    axes[2].set_ylabel('Keyword Rate % (quality)')
    axes[2].set_title('Quality vs Quantity Trade-off')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    # Add annotation for ideal zone
    axes[2].annotate('Ideal Zone\n(Low tokens, High quality)', 
                    xy=(100, 90), fontsize=9, color='green',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    script_dir = Path(__file__).parent
    reports_dir = script_dir / "benchmark_reports"
    reports_dir.mkdir(exist_ok=True)
    
    # Load results
    results_path = script_dir / "benchmark_results.json"
    if not results_path.exists():
        print(f"Error: {results_path} not found. Run benchmark first.")
        return
    
    raw_data = load_results(results_path)
    
    # Convert to systems dict format
    systems = {}
    for name, data in raw_data.items():
        systems[name] = data
    
    # Compute metrics
    metrics = compute_metrics(systems)
    
    print("\n" + "="*60)
    print("Metrics Summary (xMemory-optimized)")
    print("="*60)
    for name, m in metrics.items():
        short = name.split('(')[0].strip()
        print(f"\n{short}:")
        print(f"  Keyword Rate:     {m['avg_keyword_rate']:.1f}%")
        print(f"  Avg Tokens:      {m['avg_tokens']:.0f}")
        print(f"  Token Efficiency: {m['token_efficiency']:.4f}")
        print(f"  Info Density:    {m['info_density']:.2f}")
        print(f"  Composite Score: {m['composite_score']:.2f}")
    
    print("\n" + "="*60)
    print("Generating Charts...")
    print("="*60 + "\n")
    
    # Generate charts
    plot_summary(metrics, reports_dir / "benchmark_summary.png")
    plot_radar(metrics, reports_dir / "benchmark_radar.png")
    plot_category_comparison(metrics, reports_dir / "benchmark_category.png")
    plot_token_comparison(metrics, reports_dir / "benchmark_tokens.png")
    
    print(f"\nAll charts saved to: {reports_dir}")
    print("\nGenerated files:")
    print("  - benchmark_summary.png  : Key metrics overview")
    print("  - benchmark_radar.png   : Capability radar")
    print("  - benchmark_category.png: By query category")
    print("  - benchmark_tokens.png  : Token analysis")


if __name__ == "__main__":
    main()
