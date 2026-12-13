"""Local embedding client backed by oMLX `qwen3-embedding-4b-4bit` (2560-dim)."""

from __future__ import annotations

import json
import math
import os
import pathlib
import struct
import urllib.request
from typing import Sequence

def default_omlx_url() -> str:
    url = os.environ.get("OMLX_BASE_URL", "").strip()
    if url:
        return url.rstrip("/")
    port = os.environ.get("M5_OMLX_PORT", "").strip()
    return f"http://127.0.0.1:{port}/v1" if port else ""


DEFAULT_OMLX_URL = default_omlx_url()
DEFAULT_EMBED_MODEL = os.environ.get("PERSONAL_BRAIN_EMBED_MODEL", "qwen3-embedding-4b-4bit")
DEFAULT_API_KEY_PATH = pathlib.Path.home() / ".omlx" / "api_key"
EMBED_DIM = 2560


def read_api_key() -> str:
    env_key = os.environ.get("OMLX_API_KEY") or os.environ.get("PERSONAL_BRAIN_API_KEY")
    if env_key:
        return env_key.strip()
    if DEFAULT_API_KEY_PATH.exists():
        return DEFAULT_API_KEY_PATH.read_text().strip()
    return ""


def normalize_and_pack(vec: Sequence[float]) -> bytes:
    """L2-normalize float sequence and pack into little-endian float32 bytes for sqlite-vec."""
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm > 1e-12:
        scaled = [float(x) / norm for x in vec]
    else:
        scaled = [0.0 for _ in vec]
    return struct.pack(f"<{len(scaled)}f", *scaled)


class LocalEmbedder:
    """Thin synchronous client for local oMLX embeddings with deterministic fallback option."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = DEFAULT_EMBED_MODEL,
        timeout_s: float = 15.0,
        dim: int = EMBED_DIM,
    ) -> None:
        resolved = base_url if base_url is not None else default_omlx_url()
        self.base_url = resolved.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.dim = dim

    def embed_batch(self, texts: list[str]) -> list[bytes] | None:
        if not texts:
            return []
        if not self.base_url:
            return None
        key = read_api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = json.dumps({"model": self.model, "input": [t[:6000] for t in texts]}).encode()
        req = urllib.request.Request(f"{self.base_url}/embeddings", data=payload, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                body = json.loads(r.read())
            data = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
            if len(data) != len(texts):
                return None
            return [normalize_and_pack(item["embedding"]) for item in data]
        except Exception:
            return None

    def embed_one(self, text: str) -> bytes | None:
        res = self.embed_batch([text])
        return res[0] if res else None
