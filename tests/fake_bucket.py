"""An in-memory bucket and a scheduler that decides which request happens next.

Each actor runs in its own thread, but only one moves at a time, and it stops before and
after every request. Between requests the clock may jump past the lease time, as if the
machine had been suspended. A request already sent arrives within 0.35 of a lease time,
the bound the real client's timeouts enforce.
"""

from __future__ import annotations

import random
import threading
from collections.abc import Callable

from ledger.remote import Clock, Item, NotThere


class Schedule(Clock):
    def __init__(self, seed: int, ttl: float, pauses: bool) -> None:
        self.rng = random.Random(seed)
        self.ttl = ttl
        self.pauses = pauses
        self.now = 0.0
        self.sent: dict[int, float] = {}  # actor -> when its request in flight was sent
        self.turn = threading.Lock()
        self.gates: list[threading.Semaphore] = []
        self.waiting: set[int] = set()
        self.alive: set[int] = set()
        self.names: dict[int, int] = {}
        self.errors: list[BaseException] = []

    # the clock the code under test sees
    def mark(self) -> float:
        return self.now

    def since(self, mark: float) -> float:
        return self.now - mark

    def sleep(self, seconds: float) -> None:
        self.now += min(seconds, self._room())
        self.step()

    def _room(self) -> float:
        """How far the clock may move before some request in flight must have arrived."""
        if not self.sent:
            return float("inf")
        return max(0.0, min(self.sent.values()) + 0.35 * self.ttl - self.now)

    def _pick(self) -> None:
        if self.waiting and self.waiting == self.alive:
            overdue = [a for a, t in self.sent.items() if self.now - t >= 0.35 * self.ttl]
            chosen = self.rng.choice(sorted(overdue or self.waiting))
            self.waiting.discard(chosen)
            self.gates[chosen].release()

    def step(self) -> None:
        """Let someone else go first, perhaps."""
        me = self.names[threading.get_ident()]
        with self.turn:
            self.waiting.add(me)
            self._pick()
        self.gates[me].acquire()

    def request(self, work: Callable):
        me = self.names[threading.get_ident()]
        self.sent[me] = self.now
        self.step()
        self.now += min(self.rng.choice([0, 0.01, 0.1]) * self.ttl, self._room())
        try:
            return work()
        finally:
            del self.sent[me]
            if self.pauses and self.rng.random() < 0.1:
                self.now += min(2 * self.ttl, self._room())
            self.step()

    def run(self, actors: list[Callable[[], None]]) -> None:
        self.alive = set(range(len(actors)))
        self.gates = [threading.Semaphore(0) for _ in actors]

        def body(n: int) -> None:
            self.names[threading.get_ident()] = n
            try:
                self.step()
                actors[n]()
            except BaseException as exc:  # noqa: BLE001  (raised again by the caller)
                self.errors.append(exc)
            finally:
                with self.turn:
                    self.alive.discard(n)
                    self._pick()

        threads = [threading.Thread(target=body, args=(n,)) for n in sorted(self.alive)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
            assert not t.is_alive(), "an actor hangs"
        if self.errors:
            raise self.errors[0]


class FakeBucket:
    def __init__(self, schedule: Schedule | None = None) -> None:
        self.data: dict[str, tuple[bytes, float]] = {}
        self.schedule = schedule
        self.watch: Callable[[], None] = lambda: None  # called after every change

    def _do(self, work: Callable):
        return self.schedule.request(work) if self.schedule else work()

    def _now(self) -> float:
        return self.schedule.now if self.schedule else 0.0

    def put(self, key: str, data: bytes, sha256: str | None = None, only_new: bool = False) -> None:
        def work() -> None:
            if not (only_new and key in self.data):
                self.data[key] = (data, self._now())
                self.watch()

        self._do(work)

    def get(self, key: str) -> bytes:
        def work() -> bytes:
            if key not in self.data:
                raise NotThere(key)
            return self.data[key][0]

        return self._do(work)

    def list(self, prefix: str) -> tuple[float, list[Item]]:
        return self._do(
            lambda: (
                self._now(),
                [Item(k, len(d), t) for k, (d, t) in self.data.items() if k.startswith(prefix)],
            )
        )

    def delete(self, keys: list[str]) -> None:
        def work() -> None:
            for key in keys:
                self.data.pop(key, None)
            self.watch()

        self._do(work)
