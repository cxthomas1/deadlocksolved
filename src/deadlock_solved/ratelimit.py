"""One rate limiter shared by every process on this machine.

State lives in a small JSON file guarded by an advisory lock, so parallel
workers (threads, processes, or separate CLI runs) all draw from the same
budget. The API charges heavy endpoints by megabytes read, not by request, so
each entry carries a cost: reserve an estimate before the call with `acquire`,
then correct it with `settle` once the response reports the real cost. A
server-side 429 also pushes a "blocked until" time that every process honours.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ModuleNotFoundError:  # Windows
    import msvcrt

    FLAGS = os.O_RDWR | os.O_CREAT | os.O_BINARY
    # Windows keeps everyone else from reading locked bytes, so lock one far behind the text.
    LOCK_AT = 2**30

    def _lock(fd: int) -> None:
        while True:
            os.lseek(fd, LOCK_AT, os.SEEK_SET)
            try:
                return msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except PermissionError:  # someone else has it; LK_LOCK would give up after 10 s
                time.sleep(0.002)

    def _unlock(fd: int) -> None:
        os.lseek(fd, LOCK_AT, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    FLAGS = os.O_RDWR | os.O_CREAT

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


@dataclass(frozen=True)
class Rule:
    limit: float  # cost units allowed ...
    period: float  # ... in any window of this many seconds


class SharedRateLimiter:
    def __init__(self, path: Path, clock=time.time, sleep=time.sleep):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._sleep = sleep

    @contextmanager
    def _locked(self):
        fd = os.open(self.path, FLAGS, 0o644)
        try:
            _lock(fd)
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                raw = os.read(fd, os.fstat(fd).st_size)
                try:
                    state = json.loads(raw) if raw else {}
                except ValueError:  # torn write from a killed process
                    state = {}
                yield state
                data = json.dumps(state).encode()
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, data)
            finally:
                _unlock(fd)
        finally:
            os.close(fd)

    def _try_acquire(self, bucket: str, rules: tuple[Rule, ...], cost: float, token: str):
        """Reserve `cost` now and return 0, or return how long to wait."""
        with self._locked() as state:
            now = self._clock()
            entry = state.setdefault(bucket, {"log": [], "blocked_until": 0})
            longest = max(r.period for r in rules)
            # Ignore timestamps from the future (clock moved back).
            log = [e for e in entry["log"] if now - longest < e[0] <= now]
            wait = max(0.0, entry["blocked_until"] - now)
            for rule in rules:
                recent = [e for e in log if e[0] > now - rule.period]
                excess = sum(e[1] for e in recent) + min(cost, rule.limit) - rule.limit
                for t, c, _ in recent:  # oldest first: wait until enough has expired
                    if excess <= 0:
                        break
                    excess -= c
                    wait = max(wait, t + rule.period - now)
            if wait <= 0:
                log.append([now, cost, token])
            entry["log"] = log
            return wait

    def acquire(self, bucket: str, rules: tuple[Rule, ...], cost: float = 1) -> str:
        token = uuid.uuid4().hex
        while (wait := self._try_acquire(bucket, rules, cost, token)) > 0:
            self._sleep(min(wait + 0.01, 30))
        return token

    def settle(self, bucket: str, token: str, cost: float) -> None:
        """Replace a reservation's estimated cost with the real one."""
        with self._locked() as state:
            for e in state.get(bucket, {}).get("log", []):
                if e[2] == token:
                    e[1] = cost

    def block(self, bucket: str, seconds: float) -> None:
        """Make every process wait, e.g. after a 429 with Retry-After."""
        with self._locked() as state:
            entry = state.setdefault(bucket, {"log": [], "blocked_until": 0})
            entry["blocked_until"] = max(entry["blocked_until"], self._clock() + seconds)
