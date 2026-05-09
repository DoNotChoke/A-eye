from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

from packages.core.embeddings import l2_normalize
from packages.core.schemas import PersonalObject, SearchResult


class PersonalObjectDB:
    """FAISS/SQLite-style object store with a NumPy exact-search fallback.

    SQLite stores durable metadata. The vector matrix is persisted as
    `vectors.npy`. If `faiss` is installed, searches use IndexFlatIP; otherwise
    exact inner-product search is performed with NumPy.
    """

    def __init__(
        self,
        storage_dir: str | Path,
        dim: int | None = None,
        *,
        require_faiss: bool = False,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path = self.storage_dir / "metadata.sqlite3"
        self.vectors_path = self.storage_dir / "vectors.npy"
        self.faiss_index_path = self.storage_dir / "faiss.index"
        self.dim = dim
        self._force_numpy = False
        self._conn = sqlite3.connect(self.sqlite_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._vectors = self._load_vectors()
        if self._vectors.size:
            self.dim = int(self._vectors.shape[1])
        self._faiss = self._try_import_faiss()
        if require_faiss and self._faiss is None:
            raise RuntimeError(
                "FAISS backend requested but package 'faiss' is not importable. "
                "Install faiss-cpu or use --vector-backend numpy for a temporary fallback."
            )
        self._index = self._build_index()

    @property
    def uses_faiss(self) -> bool:
        return self._faiss is not None and self._index is not None

    @property
    def vector_count(self) -> int:
        return int(self._vectors.shape[0]) if self._vectors.size else 0

    def close(self) -> None:
        self._conn.close()

    def disable_faiss(self) -> None:
        """Force NumPy exact search even when FAISS is installed."""

        self._force_numpy = True
        self._index = None

    def add_object(
        self,
        obj: PersonalObject,
        embeddings: Iterable[np.ndarray],
        embedding_metadata: Iterable[dict] | None = None,
    ) -> str:
        vectors = list(embeddings)
        if not vectors:
            raise ValueError("add_object requires at least one embedding.")

        metadata_list = list(embedding_metadata or [{} for _ in vectors])
        if len(metadata_list) != len(vectors):
            raise ValueError("embedding_metadata length must match embeddings length.")

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO objects (
                    object_id, user_id, label, aliases_json, caption, category,
                    typical_locations_json, reference_images_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obj.object_id,
                    obj.user_id,
                    obj.label,
                    json.dumps(obj.aliases),
                    obj.caption,
                    obj.category,
                    json.dumps(obj.typical_locations),
                    json.dumps(obj.reference_images),
                    obj.created_at.isoformat(),
                    obj.updated_at.isoformat(),
                ),
            )
        self.add_embeddings(obj.object_id, vectors, metadata_list)
        return obj.object_id

    def add_embeddings(
        self,
        object_id: str,
        embeddings: Iterable[np.ndarray],
        embedding_metadata: Iterable[dict] | None = None,
    ) -> int:
        """Append embeddings to an existing personal object."""

        if self.get_object(object_id) is None:
            raise KeyError(f"Object not found: {object_id}")
        vectors = [l2_normalize(emb) for emb in embeddings]
        if not vectors:
            raise ValueError("add_embeddings requires at least one embedding.")
        self._ensure_dim(vectors[0].shape[0])
        for vector in vectors:
            self._ensure_dim(vector.shape[0])

        metadata_list = list(embedding_metadata or [{} for _ in vectors])
        if len(metadata_list) != len(vectors):
            raise ValueError("embedding_metadata length must match embeddings length.")

        with self._conn:
            start_id = self.vector_count
            for offset, metadata in enumerate(metadata_list):
                vector_id = start_id + offset
                self._conn.execute(
                    """
                    INSERT INTO embeddings (vector_id, object_id, metadata_json)
                    VALUES (?, ?, ?)
                    """,
                    (vector_id, object_id, json.dumps(metadata)),
                )
        new_matrix = np.vstack(vectors).astype(np.float32)
        if self._vectors.size:
            self._vectors = np.vstack([self._vectors, new_matrix]).astype(np.float32)
        else:
            self._vectors = new_matrix
        self._persist_vectors()
        self._index = self._build_index()
        self._persist_faiss_index()
        return len(vectors)

    def search(
        self,
        embedding: np.ndarray,
        k: int = 5,
        user_id: str | None = None,
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive.")
        if self.vector_count == 0:
            return []
        query = l2_normalize(embedding)
        self._ensure_dim(query.shape[0])
        raw = self._search_vectors(query, min(k * 4 if user_id else k, self.vector_count))
        results: list[SearchResult] = []
        for score, vector_id in raw:
            row = self._conn.execute(
                """
                SELECT e.vector_id, e.metadata_json, o.object_id, o.label, o.user_id
                FROM embeddings e
                JOIN objects o ON o.object_id = e.object_id
                WHERE e.vector_id = ?
                """,
                (int(vector_id),),
            ).fetchone()
            if row is None:
                continue
            if user_id is not None and row["user_id"] != user_id:
                continue
            results.append(
                SearchResult(
                    object_id=row["object_id"],
                    label=row["label"],
                    score=float(score),
                    vector_id=int(row["vector_id"]),
                    embedding_metadata=json.loads(row["metadata_json"] or "{}"),
                )
            )
            if len(results) >= k:
                break
        return results

    def get_object(self, object_id: str) -> PersonalObject | None:
        row = self._conn.execute(
            "SELECT * FROM objects WHERE object_id = ?",
            (object_id,),
        ).fetchone()
        if row is None:
            return None
        return PersonalObject(
            object_id=row["object_id"],
            user_id=row["user_id"],
            label=row["label"],
            aliases=json.loads(row["aliases_json"] or "[]"),
            caption=row["caption"] or "",
            category=row["category"] or "",
            typical_locations=json.loads(row["typical_locations_json"] or "[]"),
            reference_images=json.loads(row["reference_images_json"] or "[]"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_objects(self, user_id: str | None = None) -> list[PersonalObject]:
        if user_id is None:
            rows = self._conn.execute("SELECT object_id FROM objects ORDER BY label").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT object_id FROM objects WHERE user_id = ? ORDER BY label",
                (user_id,),
            ).fetchall()
        return [obj for row in rows if (obj := self.get_object(row["object_id"])) is not None]

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS objects (
                    object_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    aliases_json TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    category TEXT NOT NULL,
                    typical_locations_json TEXT NOT NULL,
                    reference_images_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vector_id INTEGER UNIQUE NOT NULL,
                    object_id TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY(object_id) REFERENCES objects(object_id)
                )
                """
            )

    def _load_vectors(self) -> np.ndarray:
        if not self.vectors_path.exists():
            if self.dim is None:
                return np.empty((0, 0), dtype=np.float32)
            return np.empty((0, self.dim), dtype=np.float32)
        vectors = np.load(self.vectors_path).astype(np.float32)
        if vectors.ndim != 2:
            raise ValueError(f"Invalid vectors.npy shape: {vectors.shape}.")
        return vectors

    def _persist_vectors(self) -> None:
        np.save(self.vectors_path, self._vectors.astype(np.float32))

    def _ensure_dim(self, dim: int) -> None:
        if self.dim is None:
            self.dim = int(dim)
            if not self._vectors.size:
                self._vectors = np.empty((0, self.dim), dtype=np.float32)
            return
        if int(dim) != self.dim:
            raise ValueError(f"Embedding dim mismatch: expected {self.dim}, got {dim}.")

    def _try_import_faiss(self):
        try:
            import faiss
        except ImportError:
            return None
        return faiss

    def _build_index(self):
        if self._force_numpy or self._faiss is None or not self._vectors.size:
            return None
        index = self._faiss.IndexFlatIP(int(self._vectors.shape[1]))
        index.add(self._vectors.astype(np.float32))
        return index

    def _persist_faiss_index(self) -> None:
        if self._faiss is None or self._index is None:
            return
        self._faiss.write_index(self._index, str(self.faiss_index_path))

    def _search_vectors(self, query: np.ndarray, k: int) -> list[tuple[float, int]]:
        if self._index is not None:
            scores, indices = self._index.search(query[None, :].astype(np.float32), k)
            return [
                (float(score), int(idx))
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]
        scores = self._vectors @ query.astype(np.float32)
        order = np.argsort(-scores)[:k]
        return [(float(scores[idx]), int(idx)) for idx in order]
