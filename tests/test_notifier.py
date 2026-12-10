"""notify_fall이 백엔드 내부 API 인증 헤더(X-API-Key)를 붙이는지 확인"""
import asyncio

import httpx

from server import notifier
from server.config import settings


def _run_with_mock(monkeypatch, api_key):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"success": True})

    real_client = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(settings, "INTERNAL_API_KEY", api_key)
    monkeypatch.setattr(notifier.httpx, "AsyncClient", fake_client)
    ok = asyncio.run(notifier.notify_fall(1, 2, 0.97, "thud"))
    return ok, captured


def test_sends_api_key_header_when_configured(monkeypatch):
    ok, captured = _run_with_mock(monkeypatch, "test-key")
    assert ok is True
    assert captured["url"].endswith("/api/internal/fall")
    assert captured["headers"].get("x-api-key") == "test-key"


def test_no_header_when_key_empty(monkeypatch):
    ok, captured = _run_with_mock(monkeypatch, "")
    assert ok is True
    assert "x-api-key" not in captured["headers"]
