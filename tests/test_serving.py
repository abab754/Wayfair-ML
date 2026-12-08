"""Tests for the FastAPI serving layer (without loading full models)."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from wands.serving.app import app, state


@pytest.fixture(autouse=True)
def _clear_state():
    state.clear()
    yield
    state.clear()


@pytest.fixture
def client():
    with patch("wands.serving.app.load_models"):
        yield TestClient(app)


class TestHealthEndpoint:
    def test_health_no_models(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "loading"
        assert data["models_loaded"] is False

    def test_health_with_models(self, client):
        state["ready"] = True
        resp = client.get("/health")
        assert resp.json()["models_loaded"] is True
        assert resp.json()["status"] == "ready"


class TestUIEndpoint:
    def test_ui_returns_html(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "WANDS Search Engine" in resp.text
