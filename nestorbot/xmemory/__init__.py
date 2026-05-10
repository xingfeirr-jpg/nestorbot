"""
xMemory module for Graph-based Hierarchical Memory.
Based on 'Beyond RAG for Agent Memory'.

Configuration:
    - Copy .env.example to .env and adjust parameters
    - Or set environment variables directly
    - See .env.example for detailed parameter explanations

Usage:
    from nestorbot.xmemory import get_config
    config = get_config()
"""

from .config import get_config, reload_config

# 预加载配置，确保首次导入时读取 .env 文件
get_config()

__all__ = ['get_config', 'reload_config']
