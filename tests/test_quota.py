from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from genie import db, intent, quota


def test_daily_and_minute_rollover(monkeypatch):
    monkeypatch.setenv("MODEL_USER_MINUTE_LIMIT", "1")
    monkeypatch.setenv("MODEL_USER_DAILY_LIMIT", "2")
    monkeypatch.setenv("MODEL_DAILY_LIMIT", "3")
    now = 86280
    monkeypatch.setattr(db, "now", lambda: now)
    quota.reserve_chat_request("one")
    db.engine.dispose()
    with pytest.raises(quota.QuotaExceeded, match="user_minute"):
        quota.reserve_chat_request("one")
    now += 60
    quota.reserve_chat_request("one")
    with pytest.raises(quota.QuotaExceeded, match="user_daily"):
        quota.reserve_chat_request("one")
    quota.reserve_chat_request("two")
    with pytest.raises(quota.QuotaExceeded, match="^daily$"):
        quota.reserve_chat_request("three")
    now += 60
    quota.reserve_chat_request("one")


def test_atomic_global_limit(monkeypatch):
    monkeypatch.setenv("MODEL_DAILY_LIMIT", "3")

    def reserve(index):
        try:
            quota.reserve_chat_request(str(index))
            return True
        except quota.QuotaExceeded:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(reserve, range(12))) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["timeout", "provider"])
async def test_billable_attempt_and_reason(monkeypatch, reason):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("MODEL_USER_DAILY_LIMIT", "1")
    monkeypatch.setenv("MODEL_REQUEST_BUDGET", "0")
    calls = []

    async def post(*args, **kwargs):
        calls.append(1)
        if reason == "timeout":
            raise httpx.ReadTimeout("test")
        return httpx.Response(503, request=httpx.Request("POST", "https://example.org"))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    for expected in [reason, "user_daily"]:
        usage = {}
        await intent.model_intent("dosa", usage, user_id="one")
        assert usage["live"] is False and usage["reason"] == expected
    assert len(calls) == 1
