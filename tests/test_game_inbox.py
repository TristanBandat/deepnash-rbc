"""The learner's side of the queue between self-play and training (async_train.GameInbox)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import torch.multiprocessing as mp

from deepnash_rbc.async_train import GameInbox, _still_full, deliver


def _wait(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.01)


def test_games_larger_than_the_pipe_arrive_without_being_asked_for():
    """Each game is larger than the 64 KB of a pipe. Reading only at every learner step
    would find one of them; the rest would still be waiting to get into the pipe."""
    q = mp.get_context("spawn").Queue(maxsize=64)
    inbox = GameInbox(q, limit=64)
    for i in range(20):
        q.put(np.full(100_000, i, dtype=np.uint8))
    _wait(lambda: len(inbox) == 20)
    assert [int(g[0]) for g in inbox.take(8)] == list(range(8))
    assert [int(g[0]) for g in inbox.take(64)] == list(range(8, 20))
    assert inbox.take(64) == []
    inbox.stop()


def test_leaves_games_in_the_queue_when_the_learner_is_behind():
    q = mp.get_context("spawn").Queue()
    inbox = GameInbox(q, limit=3)
    for i in range(10):
        q.put(i)
    _wait(lambda: len(inbox) == 3)
    time.sleep(0.1)
    assert len(inbox) == 3
    seen = []
    _wait(lambda: seen.extend(inbox.take(64)) or len(seen) == 10)
    assert seen == list(range(10))
    inbox.stop()


def test_an_error_reaches_the_learner():
    class Broken:
        def get(self, timeout):
            raise EOFError

    inbox = GameInbox(Broken(), limit=3)
    inbox._thread.join(timeout=5)
    with pytest.raises(RuntimeError):
        inbox.take(1)


def test_self_play_waits_while_the_queue_is_full():
    q = mp.get_context("spawn").Queue(maxsize=2)
    stop, played = threading.Event(), []

    def play():
        for i in range(5):
            deliver(q, i, stop.is_set)
            played.append(i)

    actor = threading.Thread(target=play)
    actor.start()
    _wait(lambda: len(played) == 2)
    time.sleep(1.2)  # longer than one try: the third game is neither lost nor passed over
    assert played == [0, 1]
    assert [q.get(timeout=5) for _ in range(3)] == [0, 1, 2]
    _wait(lambda: len(played) == 5)
    stop.set()
    deliver(q, 5, stop.is_set)  # returns at once when training stops
    actor.join(timeout=5)
    assert [q.get(timeout=5) for _ in range(2)] == [3, 4] and q.empty()


def test_a_queue_without_limit_is_read():
    q = mp.get_context("spawn").Queue(maxsize=0)
    inbox = GameInbox(q, limit=0)
    for i in range(5):
        q.put(i)
    _wait(lambda: len(inbox) == 5)
    assert inbox.take(64) == list(range(5))
    inbox.stop()


def test_waiting_works_where_queues_cannot_be_counted():
    class MacQueue:
        full_now = True

        def qsize(self):
            raise NotImplementedError

        def full(self):
            return self.full_now

    q = MacQueue()
    assert _still_full(q, 8)
    q.full_now = False
    assert not _still_full(q, 8)
