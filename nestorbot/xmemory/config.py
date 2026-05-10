"""
xMemory Configuration Loader
=============================
加载 .env 文件中的配置参数，提供默认值和类型转换
"""

import os
from pathlib import Path
from typing import Optional
from loguru import logger


def load_xmemory_config():
    """
    加载 xMemory 配置。
    
    优先从环境变量读取，其次使用 .env 文件，最后使用默认值。
    """
    # 查找 .env 文件
    env_path = Path(__file__).parent / ".env"
    
    if env_path.exists():
        # 使用 python-dotenv 或手动解析
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path, override=True)
            logger.info(f"Loaded xMemory config from {env_path}")
        except ImportError:
            # 手动解析 .env 文件
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        os.environ[key.strip()] = value.strip()
            logger.info(f"Loaded xMemory config from {env_path}")

    # 定义配置项及其默认值和转换函数
    config = {
        # RepSel 参数
        'REPSEL_ALPHA': ('float', 0.6),
        'REPSEL_THEME_BUDGET': ('int', 5),
        'REPSEL_SEMANTIC_BUDGET': ('int', 10),
        
        # UncSion 参数
        'UNCERTAINTY_THRESHOLD': ('float', 0.12),
        'MESSAGE_EXPANSION_THRESHOLD': ('float', 0.08),
        'MIN_EPISODES': ('int', 2),
        'MAX_EPISODES': ('int', 5),
        
        # Token Budget
        'TOKEN_BUDGET': ('int', 3500),
        
        # 检索参数
        'EMBEDDING_MODEL': ('str', 'text-embedding-3-small'),
        'MAX_CANDIDATE_NODES': ('int', 20),
        'MIN_KEYWORD_EXPANSION': ('int', 5),
        
        # LLM 评估参数
        'CONFIDENCE_DEFAULT': ('float', 0.5),
        'MESSAGE_EXPANSION_MIN_GAIN': ('float', 0.02),
        
        # 结构优化参数
        'MAX_THEME_SIZE': ('int', 12),
        'MIN_THEME_SIZE': ('int', 3),
        'K_NEIGHBORS': ('int', 5),
        'MAX_KNN_SEMANTICS': ('int', 3000),
        
        # Theme 分配参数
        'SIMILARITY_THRESHOLD': ('float', 0.6),
        
        # Neo4j 参数
        'NEO4J_VECTOR_DIMENSION': ('int', 1536),
        'NEO4J_VECTOR_SIMILARITY': ('str', 'cosine'),
        
        # 调试参数
        'DEBUG_LOG_CONTEXT': ('bool', False),
        'ENABLE_DETAILED_METRICS': ('bool', False),
    }
    
    result = {}
    for key, (dtype, default) in config.items():
        value = os.environ.get(key)
        if value is None:
            result[key] = default
        else:
            try:
                if dtype == 'float':
                    result[key] = float(value)
                elif dtype == 'int':
                    result[key] = int(value)
                elif dtype == 'bool':
                    result[key] = value.lower() in ('true', '1', 'yes', 'on')
                else:
                    result[key] = value
            except ValueError:
                logger.warning(f"Invalid value for {key}: {value}, using default {default}")
                result[key] = default
    
    return result


# 全局配置实例
_config: Optional[dict] = None


def get_config() -> dict:
    """获取 xMemory 配置（单例模式）"""
    global _config
    if _config is None:
        _config = load_xmemory_config()
    return _config


def reload_config():
    """重新加载配置"""
    global _config
    _config = load_xmemory_config()
    return _config