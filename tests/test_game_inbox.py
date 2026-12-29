"""The learner's side of the queue between self-play and training (async_train.GameInbox)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch.multiprocessing as mp

from deepnash_rbc.async_train import GameInbox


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
