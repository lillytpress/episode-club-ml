"""Production-style wrapper around the Anthropic Python SDK for the recommendation experiments.

Features
- **Response cache** on disk (sha256 of model + system + messages + schema): re-running the evaluation
  costs nothing and is reproducible. Cache files live in results/claude_cache/.
- **Prompt caching**: large static system prompts (the show catalog) are sent with cache_control so
  repeated calls read them from Anthropic's prompt cache.
- **Rate limiting**: a thread-safe token bucket (requests/minute) shared by worker threads.
- **Retries**: SDK retries 408/409/429/5xx with exponential backoff (max_retries=4); typed exceptions
  are mapped to clear messages, and failures are recorded instead of crashing the whole run.
- **Structured outputs** with Pydantic, so every response is schema-valid JSON.
- **Usage + cost logging** per call (input / cache-read / cache-write / output tokens).

AI attribution: written with Claude Code (Claude Opus 5.5), following the Anthropic SDK docs.
See ATTRIBUTION.md.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Type

import anthropic
from pydantic import BaseModel

from data import ROOT

MODEL = "claude-haiku-5-5"  # the model Episode Club uses in production (src/lib/claude.ts)
# USD per million tokens (Anthropic pricing for Claude Haiku 5.5, prompts <= 100K tokens).
PRICE = {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125}
CACHE_DIR = ROOT / "results" / "claude_cache"


def _load_key() -> None:
    """Use ANTHROPIC_API_KEY from the environment, else from a local .env file (never committed)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    for env in (ROOT / ".env", Path.home() / "episode-club" / ".env.local"):
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("ANTHROPIC_API_KEY="):
                    os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip('"')
                    return


class TokenBucket:
    """Allow `rate` requests per minute with bursts up to `burst`."""

    def __init__(self, rate_per_min: float, burst: int = 5):
        self.rate = rate_per_min / 60.0
        self.capacity = burst
        self.tokens = float(burst)
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
                self.last = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                wait = (1 - self.tokens) / self.rate
            time.sleep(wait)


class ClaudeRecommender:
    def __init__(self, model: str = MODEL, rate_per_min: float = 40, cache_dir: Path = CACHE_DIR):
        _load_key()
        self.client = anthropic.Anthropic(max_retries=4, timeout=120.0)
        self.model = model
        self.bucket = TokenBucket(rate_per_min)
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.used_keys: set[str] = set()
        self.stats = {"calls": 0, "cache_hits": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "cost_usd": 0.0}

    def _key(self, system: str, user: str, schema: Type[BaseModel], effort: str) -> str:
        blob = json.dumps({"m": self.model, "s": system, "u": user, "schema": schema.model_json_schema(),
                           "e": effort}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def ask(self, system: str, user: str, schema: Type[BaseModel], effort: str = "medium",
            cache_system: bool = False) -> dict:
        """Returns {"output": dict | None, "usage": {...}, "cached": bool, "error": str | None}."""
        key = self._key(system, user, schema, effort)
        with self.lock:
            self.used_keys.add(key)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            with self.lock:
                self.stats["cache_hits"] += 1
            return {**json.loads(path.read_text()), "cached": True}

        sys_block = [{"type": "text", "text": system, **({"cache_control": {"type": "ephemeral"}} if cache_system else {})}]
        self.bucket.acquire()
        t0 = time.time()
        try:
            resp = self.client.messages.parse(
                model=self.model,
                max_tokens=16000,
                system=sys_block,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort},
                output_format=schema,
            )
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Anthropic API key is missing or invalid (set ANTHROPIC_API_KEY).") from e
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            # Already retried by the SDK; record and move on so one bad call doesn't sink the run.
            with self.lock:
                self.stats["errors"] += 1
            return {"output": None, "usage": {}, "cached": False, "error": f"{type(e).__name__}: {e}"}
        except anthropic.BadRequestError as e:
            with self.lock:
                self.stats["errors"] += 1
            return {"output": None, "usage": {}, "cached": False, "error": f"BadRequest: {e}"}

        u = resp.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_read_input_tokens": u.cache_read_input_tokens or 0,
                 "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
                 "latency_sec": round(time.time() - t0, 2), "stop_reason": resp.stop_reason}
        cost = (usage["input_tokens"] * PRICE["input"] + usage["output_tokens"] * PRICE["output"]
                + usage["cache_read_input_tokens"] * PRICE["cache_read"]
                + usage["cache_creation_input_tokens"] * PRICE["cache_write"]) / 1e6
        usage["cost_usd"] = cost
        with self.lock:
            self.stats["calls"] += 1
            self.stats["cost_usd"] += cost
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                self.stats[k] += usage[k]

        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            with self.lock:
                self.stats["errors"] += 1
            return {"output": None, "usage": usage, "cached": False, "error": f"no output ({resp.stop_reason})"}
        result = {"output": resp.parsed_output.model_dump(), "usage": usage, "error": None}
        path.write_text(json.dumps(result))
        return {**result, "cached": False}


def prune_cache(client: "ClaudeRecommender") -> int:
    """Delete cached responses that the last evaluation run did not use. Returns how many were removed."""
    removed = 0
    for f in client.cache_dir.glob("*.json"):
        if f.stem not in client.used_keys:
            f.unlink()
            removed += 1
    return removed
