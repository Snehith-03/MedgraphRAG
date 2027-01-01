"""Single entry point for every LLM call in the project.

Why one client: (1) the on-disk cache makes re-runs free, (2) one rate limiter protects the
free-tier quota, (3) one place counts real calls, so "LLM calls per query" is measured honestly.
Standard library only (no extra packages).
"""
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache" / "llm"


def load_env(path: Path = ROOT / ".env") -> dict:
    """Tiny .env parser: KEY=VALUE lines, '#' comments ignored."""
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


class CacheMiss(RuntimeError):
    """Raised in cache_only mode when a request has not been answered before."""


class LLM:
    def __init__(self, provider=None, min_interval=4.1, max_retries=5):
        env = load_env()
        self.provider = provider or env.get("LLM_PROVIDER", "gemini")
        if self.provider == "gemini":
            self.key, self.model = env["LLM_API_KEY"], env["LLM_MODEL"]
        elif self.provider == "groq":
            self.key, self.model = env["GROQ_API_KEY"], env["GROQ_MODEL"]
        else:
            raise ValueError(f"unknown provider {self.provider!r}")
        self.min_interval = min_interval  # 15 requests/minute => 4 s; 4.1 s for safety
        self.max_retries = max_retries
        self._last_call = 0.0
        self.use_cache = True   # set False to force real calls (needed for valid latency numbers)
        self.cache_only = False  # set True to GUARANTEE zero API calls: a cache miss raises instead of calling
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.reset_stats()

    # ---- statistics (read by the evaluation harness) ----
    def reset_stats(self):
        self.stats = {"calls": 0, "cache_hits": 0, "latency_s": 0.0,
                      "prompt_tokens": 0, "output_tokens": 0}

    # ---- public API ----
    def chat(self, prompt: str, system: str = "", temperature: float = 0.0) -> dict:
        """Returns {text, cached, latency_s}. Counts a real call only on a cache miss."""
        key = hashlib.sha256(
            json.dumps([self.provider, self.model, system, prompt, temperature]).encode()
        ).hexdigest()
        cache_file = CACHE_DIR / f"{key}.json"
        if self.use_cache and cache_file.exists():
            self.stats["cache_hits"] += 1
            rec = json.loads(cache_file.read_text(encoding="utf-8"))
            return {"text": rec["text"], "cached": True, "latency_s": 0.0}
        if self.cache_only:
            raise CacheMiss("this exact request is not in the cache; cache_only mode makes no API calls")

        text, pt, ot = self._call_with_retry(prompt, system, temperature)
        # Latency = the successful request only. Rate-limiter pauses and 429 retry waits are
        # deliberate quota protection, not model latency, so they are excluded.
        latency = self.last_request_s

        self.stats["calls"] += 1
        self.stats["latency_s"] += latency
        self.stats["prompt_tokens"] += pt
        self.stats["output_tokens"] += ot
        cache_file.write_text(json.dumps({"text": text, "model": self.model}), encoding="utf-8")
        return {"text": text, "cached": False, "latency_s": latency}

    # ---- internals ----
    def _call_with_retry(self, prompt, system, temperature):
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                t_req = time.perf_counter()
                out = self._request(prompt, system, temperature)
                self.last_request_s = time.perf_counter() - t_req  # network + model time only
                return out
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:200].replace(self.key, "<key>")
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(10 * 2 ** attempt)  # 10s, 20s, 40s, 80s
                    continue
                raise RuntimeError(f"{self.provider} HTTP {e.code}: {body}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                # slow or dropped connection (not an HTTP status): wait and try again
                if attempt < self.max_retries - 1:
                    time.sleep(10 * 2 ** attempt)
                    continue
                raise RuntimeError(f"{self.provider} network error after {self.max_retries} tries: {e!r}") from None
        raise RuntimeError("retries exhausted")

    def _post(self, url, payload, headers):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "User-Agent": "medrag-student-project/0.1",  # Groq's Cloudflare blocks urllib's default UA
                     **headers})
        return json.load(urllib.request.urlopen(req, timeout=120))

    def _request(self, prompt, system, temperature):
        if self.provider == "gemini":
            payload = {"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": temperature}}
            if system:
                payload["systemInstruction"] = {"parts": [{"text": system}]}
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            d = self._post(url, payload, {"x-goog-api-key": self.key})
            parts = d["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            u = d.get("usageMetadata", {})
            return text, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)
        # groq: OpenAI-compatible chat completions
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        d = self._post("https://api.groq.com/openai/v1/chat/completions",
                       {"model": self.model, "messages": messages, "temperature": temperature},
                       {"Authorization": f"Bearer {self.key}"})
        u = d.get("usage", {})
        return (d["choices"][0]["message"]["content"],
                u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
