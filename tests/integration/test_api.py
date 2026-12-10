"""Opt-in integration tests for a running CryptoAuditAI API.

Set CRYPTOAUDITAI_TEST_BASE_URL (for example http://127.0.0.1:8000) to run.
Tests skip automatically when the backend URL is not configured.
"""

import os

import pytest

httpx = pytest.importorskip("httpx")
BASE_URL = os.getenv("CRYPTOAUDITAI_TEST_BASE_URL")
pytestmark = pytest.mark.integration


@pytest.mark.skipif(
    not BASE_URL,
    reason="Set CRYPTOAUDITAI_TEST_BASE_URL to run live API integration tests",
)
def test_health_endpoint_returns_service_status():
    response = httpx.get(f"{BASE_URL.rstrip('/')}/health", timeout=10.0)
    assert response.status_code == 200
    payload = response.json()
    assert payload.get("status") == "healthy"
    assert payload.get("database") in {"connected", "disconnected"}
