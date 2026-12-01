"""LLM inference backends for Apple Silicon: MLX (mlx-lm) and Ollama (llama.cpp/Metal).

Each backend exposes the same small interface so the benchmark, the telemetry and
the analysis are backend-independent:

    load(model)                      -> LoadInfo (load seconds, weight bytes actually resident)
    generate(prompt_tokens|text, n)  -> GenResult (TTFT, per-token timestamps, token ids/text)
    perplexity(tokens, window)       -> float or None (only where logits are accessible)
    tokenize(text)                   -> list[int] or None

Timing boundaries are explicit in GenResult.boundary, because the two backends
measure differently: MLX is timed in-process around each yielded token (wall
clock, Python included); Ollama reports server-side nanosecond durations for
prompt evaluation and token generation (no HTTP time). They are labelled, never
mixed in one ratio without saying so.
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field


@dataclass
class LoadInfo:
    model: str
    load_s: float
    weight_bytes: int | None
    detail: dict = field(default_factory=dict)


@dataclass
class GenResult:
    prompt_tokens: int
    generated_tokens: int
    ttft_s: float                    # prompt processing + first token
    decode_s: float                  # time for tokens 2..n
    token_times_s: list[float]       # timestamp of each generated token from request start (MLX only)
    text: str
    token_ids: list[int] | None
    boundary: str
    peak_memory_bytes: int | None = None

    @property
    def prefill_tps(self) -> float | None:
        return self.prompt_tokens / self.ttft_s if self.ttft_s > 0 else None

    @property
    def decode_tps(self) -> float | None:
        n = self.generated_tokens - 1
        return n / self.decode_s if n > 0 and self.decode_s > 0 else None


class MLXBackend:
    name = "mlx"

    def __init__(self):
        import mlx.core as mx  # noqa: F401  (fail fast if MLX is missing)
        self.model = self.tok = None

    def load(self, repo: str) -> LoadInfo:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm import load
        t0 = time.perf_counter()
        self.model, self.tok = load(repo)
        mx.eval(self.model.parameters())
        dt = time.perf_counter() - t0
        nbytes = sum(v.nbytes for _, v in tree_flatten(self.model.parameters()))
        return LoadInfo(repo, dt, int(nbytes), {"params_tensors": len(tree_flatten(self.model.parameters()))})

    def tokenize(self, text: str):
        return list(self.tok.encode(text))

    def detokenize(self, ids):
        return self.tok.decode(ids)

    def generate(self, prompt_ids: list[int], max_tokens: int) -> GenResult:
        import mlx.core as mx
        from mlx_lm import stream_generate
        try:
            mx.reset_peak_memory()
        except AttributeError:
            pass
        t0 = time.perf_counter()
        times, ids, text, last = [], [], [], None
        for resp in stream_generate(self.model, self.tok, prompt_ids, max_tokens=max_tokens):
            times.append(time.perf_counter() - t0)
            ids.append(int(resp.token))
            text.append(resp.text)
            last = resp
        peak = None
        try:
            peak = int(mx.get_peak_memory())
        except AttributeError:
            peak = int(getattr(last, "peak_memory", 0) * 1e9) or None
        return GenResult(len(prompt_ids), len(ids), times[0] if times else 0.0,
                         (times[-1] - times[0]) if len(times) > 1 else 0.0, times, "".join(text), ids,
                         "in-process wall clock around mlx_lm.stream_generate yields (greedy)", peak)

    def perplexity(self, ids: list[int], window: int = 512) -> float | None:
        """Non-overlapping windows; mean token NLL over all predicted positions."""
        import mlx.core as mx
        import mlx.nn as nn
        nll, count = 0.0, 0
        for i in range(0, len(ids) - 1, window):
            chunk = ids[i:i + window + 1]
            if len(chunk) < 2:
                break
            x = mx.array(chunk[:-1])[None]
            y = mx.array(chunk[1:])[None]
            logits = self.model(x).astype(mx.float32)
            loss = nn.losses.cross_entropy(logits, y, reduction="sum")
            mx.eval(loss)
            nll += float(loss)
            count += len(chunk) - 1
        import math
        return math.exp(nll / count) if count else None


class OllamaBackend:
    """Talks to a running `ollama serve` (default http://127.0.0.1:11434)."""
    name = "ollama"

    def __init__(self, host="http://127.0.0.1:11434", opener=urllib.request.urlopen, timeout=600):
        self.host, self.opener, self.timeout = host.rstrip("/"), opener, timeout
        self.model = None

    def _post(self, path, body):
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.opener(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def _get(self, path):
        with self.opener(urllib.request.Request(self.host + path), timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def load(self, model: str) -> LoadInfo:
        self.model = model
        tags = self._get("/api/tags").get("models", [])
        entry = next((m for m in tags if m.get("name") == model or m.get("model") == model), None)
        if entry is None:
            raise RuntimeError(f"ollama model {model!r} not pulled; run `ollama pull {model}`")
        t0 = time.perf_counter()
        r = self._post("/api/generate", {"model": model, "prompt": "", "keep_alive": "10m", "stream": False})
        return LoadInfo(model, time.perf_counter() - t0, int(entry.get("size") or 0) or None,
                        {"details": entry.get("details", {}), "load_duration_ns": r.get("load_duration")})

    def tokenize(self, text):
        return None          # tokenizer not exposed; prompts are text, counts come back from the server

    def generate(self, prompt_text: str, max_tokens: int) -> GenResult:
        r = self._post("/api/generate", {"model": self.model, "prompt": prompt_text, "raw": True, "stream": False,
                                         "keep_alive": "10m",
                                         "options": {"num_predict": max_tokens, "temperature": 0, "seed": 0,
                                                     "num_ctx": 8192}})
        pe, pd = int(r.get("prompt_eval_count", 0)), r.get("prompt_eval_duration", 0) / 1e9
        ec, ed = int(r.get("eval_count", 0)), r.get("eval_duration", 0) / 1e9
        per_tok = ed / ec if ec else 0.0
        # Ollama's eval_duration covers all generated tokens; TTFT = prompt eval + one token.
        return GenResult(pe, ec, pd + per_tok, ed - per_tok if ec > 1 else 0.0, [], r.get("response", ""), None,
                         "server-side ns durations from Ollama (prompt_eval_duration, eval_duration); excludes HTTP",
                         None)

    def perplexity(self, ids, window=512):
        return None
