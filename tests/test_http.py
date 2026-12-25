"""The limiter must hold across processes; the client must cache and resume."""

import json
import multiprocessing as mp
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from deadlock_solved.http import Client
from deadlock_solved.ratelimit import Rule, SharedRateLimiter


def _worker(path, n, out):
    lim = SharedRateLimiter(path)
    for _ in range(n):
        lim.acquire("api", (Rule(5, 0.5),))
        out.put(time.time())


def test_limit_holds_across_processes(tmp_path):
    out = mp.Queue()
    procs = [mp.Process(target=_worker, args=(tmp_path / "rl.json", 5, out)) for _ in range(4)]
    [p.start() for p in procs]
    times = sorted(out.get(timeout=20) for _ in range(20))
    [p.join() for p in procs]
    # Allow a little scheduling jitter between taking the slot and the timestamp.
    for a, b in zip(times, times[5:]):
        assert b - a > 0.4


def test_block_stops_everyone(tmp_path):
    now = [100.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    a = SharedRateLimiter(tmp_path / "rl.json", clock=lambda: now[0], sleep=sleep)
    b = SharedRateLimiter(tmp_path / "rl.json", clock=lambda: now[0], sleep=sleep)
    a.block("api", 10)
    b.acquire("api", (Rule(5, 1),))
    assert sum(slept) >= 10


@pytest.fixture
def server():
    hits = {"json": 0, "flaky": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/json"):
                hits["json"] += 1
                body = json.dumps({"n": hits["json"]}).encode()
                self.send_response(200)
            else:
                hits["flaky"] += 1
                body = b'{"ok": true}'
                self.send_response(429 if hits["flaky"] == 1 else 200)
                self.send_header("Retry-After", "0")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", hits
    srv.shutdown()


@pytest.fixture
def client(tmp_path):
    c = Client(tmp_path / "cache", SharedRateLimiter(tmp_path / "rl.json"), (Rule(100, 1),))
    c.session.trust_env = False
    return c


def test_json_is_cached_regardless_of_param_order(server, client):
    base, hits = server
    assert client.get_json(base + "/json", {"a": 1, "b": 2}) == {"n": 1}
    assert client.get_json(base + "/json", {"b": 2, "a": 1}) == {"n": 1}
    assert client.get_json(base + "/json", {"a": 1, "b": 3}) == {"n": 2}
    assert hits["json"] == 2


def test_429_is_retried(server, client):
    base, hits = server
    assert client.get_json(base + "/flaky") == {"ok": True}
    assert hits["flaky"] == 2


def test_costs_are_budgeted_and_settled(tmp_path):
    now = [1000.0]

    def sleep(s):
        now[0] += s

    lim = SharedRateLimiter(tmp_path / "rl.json", clock=lambda: now[0], sleep=sleep)
    rules = (Rule(100, 60),)
    token = lim.acquire("api", rules, cost=90)
    lim.settle("api", token, 40)  # cheaper than feared: room for 60 more
    lim.acquire("api", rules, cost=60)
    assert now[0] == 1000
    lim.acquire("api", rules, cost=10)  # must wait for the first to expire
    assert now[0] >= 1060
