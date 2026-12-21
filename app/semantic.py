from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SemanticEmbeddingError(RuntimeError):
    pass


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class SemanticEmbedder:
    """Optional lazy sentence-transformers embedder with in-memory/disk cache."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str | None = None,
        cache_path: Path | None = None,
        batch_size: int = 32,
    ):
        self.model_name = (
            model_name
            or os.getenv("EMBEDDING_MODEL")
            or DEFAULT_EMBEDDING_MODEL
        )
        self.device = device or os.getenv("EMBEDDING_DEVICE", "auto")
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else Path(os.getenv("EMBEDDING_CACHE_PATH", "models/embedding_cache.json"))
        )
        self.batch_size = max(1, int(batch_size))
        self._model: Any = None
        self._memory_cache: dict[str, list[float]] = {}
        self._disk_loaded = False

    def _load_disk_cache(self) -> None:
        if self._disk_loaded:
            return
        self._disk_loaded = True

        if not self.cache_path or not self.cache_path.exists():
            return

        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, list) and value:
                        self._memory_cache[str(key)] = [float(x) for x in value]
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Could not load embedding cache: %s", exc)

    def _save_disk_cache(self) -> None:
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._memory_cache, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Could not write embedding cache: %s", exc)

    def _load_model(self) -> None:
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SemanticEmbeddingError(
                "Semantic deduplication requires optional package "
                "'sentence-transformers'. Install it with: "
                "pip install sentence-transformers"
            ) from exc

        device = self.device
        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"

        try:
            self._model = SentenceTransformer(
                self.model_name,
                device=device,
            )
        except Exception as exc:
            raise SemanticEmbeddingError(
                f"Failed to load embedding model '{self.model_name}': {exc}"
            ) from exc

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        self._load_disk_cache()

        normalized = [" ".join(str(text).split()).strip() for text in texts]
        missing = list(dict.fromkeys(t for t in normalized if t and t not in self._memory_cache))

        if missing:
            self._load_model()
            try:
                vectors = self._model.encode(
                    missing,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )
            except Exception as exc:
                raise SemanticEmbeddingError(
                    f"Embedding generation failed: {exc}"
                ) from exc

            for text, vector in zip(missing, vectors):
                self._memory_cache[text] = [float(x) for x in vector]

            self._save_disk_cache()

        return [self._memory_cache.get(text, []) for text in normalized]
