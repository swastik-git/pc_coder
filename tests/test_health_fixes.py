"""Regression test: the spend ledger is written from worker threads (embeddings, sub-agents)."""

from __future__ import annotations

import concurrent.futures

from pcoder.ledger import Ledger


def test_ledger_can_be_written_from_another_thread(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    try:
        def write(n):
            ledger.record("root", "embed:model", n, 0, 0, n)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write, range(40)))  # an embedding call finishing in a worker thread
        assert ledger.spent_today() == sum(range(40))
        assert ledger.dollars_today() == sum(range(40)) / 1_000_000
    finally:
        ledger.close()
