from dataclasses import dataclass
from typing import List, Optional, Dict, Any


@dataclass
class FeatureColumn:
    """特征列定义"""
    name: str
    type: str  # 'sparse', 'dense', 'varlen_sparse', 'sequence'
    vocab_size: Optional[int] = None
    emb_dim: Optional[int] = None
    emb_name: Optional[str] = None
    group: Optional[List[str]] = None
    max_len: Optional[int] = None
    combiner: str = 'mean'  # 'mean', 'sum', 'max'
    
    def __post_init__(self):
        if self.group is None:
            self.group = []


__all__ = ['FeatureColumn']