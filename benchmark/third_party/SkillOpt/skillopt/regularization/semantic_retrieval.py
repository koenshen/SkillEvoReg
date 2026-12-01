"""Dense embeddings for regularization atom retrieval.

The Regularization compares short English rule atoms symmetrically.  It therefore
encodes both sides without a query instruction, L2-normalizes the vectors,
and uses cosine similarity.  The default is a local ONNX model. Runs using a remote provider explicitly
configure an embeddings endpoint, model, and credentials.
"""
from __future__ import annotations

import json
import os
import time
import threading
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_EMBEDDING_MATCH_THRESHOLD = 0.75
EMBEDDING_METRIC = "cosine"


class LocalEmbeddingError(RuntimeError):
    """Raised when the pinned local embedding runtime is unavailable."""


def _resolve_model_root(model_id_or_path: str) -> Path:
    override = os.environ.get("SKILLEVOREG_EMBEDDING_MODEL_PATH", "").strip()
    requested = override or model_id_or_path
    direct = Path(requested).expanduser()
    if direct.is_dir():
        return direct.resolve()
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(
            repo_id=requested,
            local_files_only=True,
        )).resolve()
    except Exception as exc:  # pragma: no cover - exact hub exception varies
        raise LocalEmbeddingError(
            f"embedding model {requested!r} is not available locally; run "
            f"`hf download {requested}` before starting the experiment"
        ) from exc


class _OnnxSentenceEmbedder:
    def __init__(self, model_id_or_path: str) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - dependency preflight
            raise LocalEmbeddingError(
                "local embedding retrieval requires onnxruntime and tokenizers"
            ) from exc

        self.model_id = model_id_or_path
        self.model_root = _resolve_model_root(model_id_or_path)
        tokenizer_path = self.model_root / "tokenizer.json"
        model_path = self.model_root / "onnx" / "model.onnx"
        if not tokenizer_path.is_file() or not model_path.is_file():
            raise LocalEmbeddingError(
                f"embedding snapshot is incomplete: {self.model_root}"
            )

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=512)
        pad_id = self.tokenizer.token_to_id("[PAD]")
        self.tokenizer.enable_padding(
            pad_id=0 if pad_id is None else pad_id,
            pad_token="[PAD]",
        )

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = max(
            1, int(os.environ.get("SKILLEVOREG_EMBEDDING_THREADS", "2"))
        )
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 768), dtype=np.float32)
        normalized_texts = [str(text).strip() for text in texts]
        missing = list(dict.fromkeys(
            text for text in normalized_texts if text not in self._cache
        ))
        if missing:
            encodings = self.tokenizer.encode_batch(missing)
            feeds = {
                "input_ids": np.asarray(
                    [encoding.ids for encoding in encodings], dtype=np.int64
                ),
                "attention_mask": np.asarray(
                    [encoding.attention_mask for encoding in encodings],
                    dtype=np.int64,
                ),
                "token_type_ids": np.asarray(
                    [encoding.type_ids for encoding in encodings], dtype=np.int64
                ),
            }
            with self._lock:
                hidden = self.session.run(["last_hidden_state"], feeds)[0]
            vectors = np.asarray(hidden[:, 0, :], dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.maximum(norms, np.finfo(np.float32).eps)
            self._cache.update(zip(missing, vectors, strict=True))
        return np.stack([self._cache[text] for text in normalized_texts])


@lru_cache(maxsize=4)
def _embedder(model_id_or_path: str) -> _OnnxSentenceEmbedder:
    return _OnnxSentenceEmbedder(model_id_or_path)


class _RemoteSentenceEmbedder:
    """OpenAI-compatible dense embeddings, cached separately per endpoint and model."""

    def __init__(self, endpoint: str, model: str) -> None:
        self.endpoint = endpoint
        self.model = model
        self.dimension = 1024 if model == "BAAI/bge-m3" else None
        self.cache: dict[str, np.ndarray] = {}
        self.lock = threading.Lock()

    def _vectors(self, payload: dict, count: int) -> np.ndarray:
        if payload.get("model") not in (None, self.model):
            raise ValueError("Embedding response model differs from the requested model")
        entries = payload["data"]
        if len(entries) != count:
            raise ValueError("Embedding response has an unexpected number of items")
        if any(type(entry["index"]) is not int for entry in entries):
            raise ValueError("Embedding response has a non-integer index")
        ordered = sorted(entries, key=lambda entry: entry["index"])
        if [entry["index"] for entry in ordered] != list(range(count)):
            raise ValueError("Embedding response has missing or duplicate indices")
        vectors = np.asarray([entry["embedding"] for entry in ordered], dtype=np.float32)
        if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding vectors")
        if self.dimension is not None and vectors.shape[1] != self.dimension:
            raise ValueError("Embedding vector dimension changed or differs from model")
        norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
        if not np.all(norms > 0):
            raise ValueError("Embedding response contains a zero-length vector")
        self.dimension = vectors.shape[1]
        return (vectors / norms).astype(np.float32)

    def _request(self, batch: list[str]) -> np.ndarray:
        import httpx

        body = {"model": self.model, "input": batch, "encoding_format": "float"}
        headers = {"Authorization": "Bearer " + os.environ["EMBEDDING_API_KEY"]}
        for attempt in range(1, 4):
            event = {"model": self.model, "input_count": len(batch), "attempt": attempt,
                     "status": None, "usage": {}, "error": None}
            try:
                response = httpx.post(self.endpoint, headers=headers, json=body, timeout=60.0)
                event["status"] = response.status_code
                response.raise_for_status()
                payload = response.json()
                event["usage"] = payload.get("usage") or {}
                return self._vectors(payload, len(batch))
            except Exception as exc:
                event["error"] = type(exc).__name__
                retryable = isinstance(exc, httpx.TransportError) or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and (exc.response.status_code in (408, 429) or exc.response.status_code >= 500)
                )
                if attempt == 3 or not retryable:
                    raise
            finally:
                audit = os.environ.get("SKILLEVOREG_EMBEDDING_AUDIT_PATH")
                if audit:
                    with Path(audit).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            time.sleep(2 ** (attempt - 1))

    def similarities(self, left: Sequence[str], right: Sequence[str]) -> np.ndarray:
        texts = [str(text).strip() for text in (*left, *right)]
        with self.lock:
            # Blank source spans (deletions) cannot be semantic matches.
            missing = list(dict.fromkeys(text for text in texts if text and text not in self.cache))
            for offset in range(0, len(missing), 16):
                batch = missing[offset:offset + 16]
                self.cache.update(zip(batch, self._request(batch), strict=True))
            if self.dimension is None:
                return np.zeros((len(left), len(right)), dtype=np.float32)
            blank = np.zeros(self.dimension, dtype=np.float32)
            vectors = np.stack([self.cache.get(text, blank) for text in texts])
        return vectors[:len(left)] @ vectors[len(left):].T


@lru_cache(maxsize=4)
def _remote_embedder(endpoint: str, model: str) -> _RemoteSentenceEmbedder:
    return _RemoteSentenceEmbedder(endpoint, model)


def cosine_similarity_matrix(
    left: Sequence[str],
    right: Sequence[str],
    *,
    model_id_or_path: str = DEFAULT_EMBEDDING_MODEL,
) -> np.ndarray:
    """Return normalized dense cosine similarities for two atom collections."""
    if not left or not right:
        return np.empty((len(left), len(right)), dtype=np.float32)
    endpoint = os.environ.get("EMBEDDING_BASE_URL", "").strip()
    if endpoint:
        model = os.environ.get("EMBEDDING_MODEL", "").strip()
        if not os.environ.get("EMBEDDING_API_KEY") or model != model_id_or_path:
            raise ValueError("Remote embedding requires a key and EMBEDDING_MODEL matching the run config")
        return _remote_embedder(endpoint, model).similarities(left, right)
    model = _embedder(model_id_or_path)
    return model.encode(left) @ model.encode(right).T


__all__ = [
    "DEFAULT_EMBEDDING_MATCH_THRESHOLD",
    "DEFAULT_EMBEDDING_MODEL",
    "EMBEDDING_METRIC",
    "LocalEmbeddingError",
    "cosine_similarity_matrix",
]
