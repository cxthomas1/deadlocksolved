"""Cached, rate-limited HTTP client for the Deadlock API.

* `get_json` stores every response on disk, keyed by URL and sorted
  parameters, so a re-run reads the cache instead of the API.
* `fetch_json` is uncached, for bulk responses that the caller stores itself in
  a compact form (see fetch.py, whose parquet files are the resumable cache).
* Secrets go in headers only: never in URLs, cache keys or logs.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import random
import threading
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import requests

from .ratelimit import Rule, SharedRateLimiter

log = logging.getLogger(__name__)
RETRY_STATUS = {429, 500, 502, 503, 504}


class ApiError(RuntimeError):
    def __init__(self, status: int, url: str, body: str):
        super().__init__(f"HTTP {status} for {url}: {body[:300]}")
        self.status = status


class Client:
    def __init__(
        self,
        cache_dir: Path,
        limiter: SharedRateLimiter,
        rules: tuple[Rule, ...],
        headers: dict[str, str] | None = None,
        max_tries: int = 7,
        timeout: float = 180,
        measure_cost=lambda resp: None,
    ):
        self.cache_dir = Path(cache_dir)
        self.limiter = limiter
        self.rules = rules
        self.max_tries = max_tries
        self.timeout = timeout
        self.measure_cost = measure_cost
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "deadlock-solved"
        self.session.headers.update(headers or {})

    @staticmethod
    def full_url(url: str, params: dict | None) -> str:
        items = sorted((k, v) for k, v in (params or {}).items() if v is not None)
        return f"{url}?{urlencode(items, doseq=True)}" if items else url

    def cache_path(self, url: str, params: dict | None = None) -> Path:
        full = self.full_url(url, params)
        parts = urlsplit(url)
        name = parts.path.strip("/").replace("/", "_") or "root"
        digest = hashlib.sha256(full.encode()).hexdigest()[:20]
        host = parts.netloc.replace(":", "_")  # Windows allows no colon, as before a port
        return self.cache_dir / host / name / f"{digest}.json.gz"

    def _request(self, url: str, cost: float):
        bucket = urlsplit(url).netloc
        for attempt in range(1, self.max_tries + 1):
            token = self.limiter.acquire(bucket, self.rules, cost)
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt == self.max_tries:
                    raise
                delay = min(60, 2**attempt) * random.uniform(0.7, 1.3)
                log.warning("%s; retry in %.0fs", type(exc).__name__, delay)
                time.sleep(delay)
                continue
            real = self.measure_cost(resp)
            if real is not None:
                self.limiter.settle(bucket, token, real)
            if resp.status_code not in RETRY_STATUS:
                return resp
            if attempt == self.max_tries:
                break
            after = resp.headers.get("Retry-After", "")
            delay = (
                float(after) if after.isdigit() else min(60, 2**attempt) * random.uniform(0.7, 1.3)
            )
            log.warning("HTTP %s; retry in %.0fs", resp.status_code, delay)
            if resp.status_code == 429:
                self.limiter.block(bucket, delay)  # every worker backs off
            else:
                time.sleep(delay)
        raise ApiError(resp.status_code, url, resp.text)

    def fetch_json(self, url: str, params: dict | None = None, cost: float = 1):
        full = self.full_url(url, params)
        resp = self._request(full, cost)
        if resp.status_code != 200:
            raise ApiError(resp.status_code, full, resp.text)
        return resp.json()

    def get_json(self, url: str, params: dict | None = None, max_age: float | None = None):
        """GET JSON through the disk cache. `max_age` in seconds; None = forever."""
        path = self.cache_path(url, params)
        if path.exists() and (max_age is None or time.time() - path.stat().st_mtime < max_age):
            with gzip.open(path, "rt") as fh:
                return json.load(fh)["body"]
        body = self.fetch_json(url, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        with gzip.open(tmp, "wt") as fh:
            json.dump({"url": self.full_url(url, params), "body": body}, fh)
        try:
            tmp.replace(path)
        except PermissionError:  # Windows: another program is reading the old one just now
            tmp.unlink(missing_ok=True)
        return body

    def get_bytes(self, url: str) -> bytes:
        """GET a file that never changes, through the disk cache."""
        path = self.cache_path(url).with_suffix("").with_suffix(".bin")
        if not path.exists():
            resp = self._request(url, 1)
            if resp.status_code != 200:
                raise ApiError(resp.status_code, url, resp.text)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp{os.getpid()}-{threading.get_ident()}")
            tmp.write_bytes(resp.content)
            tmp.replace(path)
        return path.read_bytes()
