import asyncio
import logging
import threading
import time

from app import main


async def _wait_for_thread_event(event: threading.Event, timeout: float = 1.0):
    await asyncio.wait_for(asyncio.to_thread(event.wait), timeout=timeout)


def test_expiry_task_starts_and_runs_periodically(monkeypatch):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 0.01)
    calls = 0
    second_run = threading.Event()

    def expire():
        nonlocal calls
        calls += 1
        if calls >= 2:
            second_run.set()
        return []

    monkeypatch.setattr(main, "expire_inactive_sessions", expire)

    async def run():
        async with main.lifespan(main.app):
            task = main.app.state.session_expiry_task
            assert not task.done()
            await _wait_for_thread_event(second_run)
            assert calls >= 2

    asyncio.run(run())


def test_expiry_failure_does_not_stop_later_runs(monkeypatch, caplog):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 0.01)
    calls = 0
    later_run = threading.Event()

    def expire():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("synthetic storage failure")
        later_run.set()
        return []

    monkeypatch.setattr(main, "expire_inactive_sessions", expire)
    caplog.set_level(logging.ERROR, logger="app.main")

    async def run():
        async with main.lifespan(main.app):
            await _wait_for_thread_event(later_run)

    asyncio.run(run())
    assert calls >= 2
    assert "session_expiry_run_failed" in caplog.text


def test_expiry_runs_off_event_loop(monkeypatch):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 1)
    started = threading.Event()
    finished = threading.Event()

    def expire():
        started.set()
        time.sleep(0.2)
        finished.set()
        return []

    monkeypatch.setattr(main, "expire_inactive_sessions", expire)

    async def run():
        async with main.lifespan(main.app):
            await _wait_for_thread_event(started)
            # This timer must run while the synchronous storage call is still blocked.
            await asyncio.wait_for(asyncio.sleep(0.02), timeout=0.1)
            assert not finished.is_set()
            await _wait_for_thread_event(finished)

    asyncio.run(run())


def test_shutdown_cancels_and_awaits_expiry_task(monkeypatch):
    monkeypatch.setattr(main, "SESSION_EXPIRY_CHECK_INTERVAL_SECONDS", 60)
    monkeypatch.setattr(main, "expire_inactive_sessions", lambda: [])

    async def run():
        async with main.lifespan(main.app):
            task = main.app.state.session_expiry_task
            await asyncio.sleep(0)
            assert not task.done()
        assert task.done()
        assert task.cancelled()

    asyncio.run(run())
