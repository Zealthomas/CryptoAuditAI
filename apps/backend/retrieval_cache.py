"""In-memory, batched FAISS retrieval optimization."""

from __future__ import annotations

import asyncio
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import faiss
import numpy as np


class WarmIndexCache:
    """Keep per-user indexes and metadata in memory between requests."""

    def __init__(self, dim: int = 384, indexes_dir: str = "indexes"):
        self.dim = dim
        self.indexes_dir = Path(indexes_dir)
        self._cache: Dict[int, Tuple[object, dict, list]] = {}
        self._locks: Dict[int, asyncio.Lock] = {}

    def lock_for(self, user_id: int) -> asyncio.Lock:
        return self._locks.setdefault(user_id, asyncio.Lock())

    def load(self, user_id: int) -> Optional[Tuple[object, dict, list]]:
        if user_id in self._cache:
            return self._cache[user_id]

        user_dir = self.indexes_dir / f"user_{user_id}"
        index_path = user_dir / "faiss_index.idx"
        id_map_path = user_dir / "id_map.pkl"
        metadata_path = user_dir / "metadata.pkl"
        if not (index_path.exists() and id_map_path.exists() and metadata_path.exists()):
            return None

        with id_map_path.open("rb") as handle:
            id_map = pickle.load(handle)
        with metadata_path.open("rb") as handle:
            metadata = pickle.load(handle)
        index = faiss.read_index(str(index_path))
        if index.d != self.dim:
            return None

        loaded = (index, id_map, metadata)
        self._cache[user_id] = loaded
        return loaded

    def save(self, user_id: int, index: object, id_map: dict, metadata: list) -> None:
        user_dir = self.indexes_dir / f"user_{user_id}"
        user_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(user_dir / "faiss_index.idx"))
        with (user_dir / "id_map.pkl").open("wb") as handle:
            pickle.dump(id_map, handle)
        with (user_dir / "metadata.pkl").open("wb") as handle:
            pickle.dump(metadata, handle)
        self._cache[user_id] = (index, id_map, metadata)

    def invalidate(self, user_id: int) -> None:
        self._cache.pop(user_id, None)
