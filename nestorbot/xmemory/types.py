from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np


@dataclass
class MessageBlock:
    """A block of raw messages."""

    content: str
    role: str
    timestamp: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Episode:
    """An episode summarizing a contiguous block of messages."""

    id: str
    summary: str
    messages: List[MessageBlock]
    embedding: Optional[List[float]] = None
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Semantic:
    """
    A semantic unit distilled from an episode.
    Represents a reusable fact or concept.
    """

    id: str
    content: str
    embedding: List[float]
    episode_id: str
    theme_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def embedding_np(self) -> np.ndarray:
        return np.array(self.embedding)


@dataclass
class Theme:
    """
    A high-level theme grouping related semantics.
    """

    id: str
    title: str
    embedding: List[float]  # Centroid embedding
    semantics: List[str] = field(default_factory=list)  # List of Semantic IDs
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def embedding_np(self) -> np.ndarray:
        return np.array(self.embedding)
