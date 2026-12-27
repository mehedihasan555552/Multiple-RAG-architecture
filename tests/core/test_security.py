import pytest
from django.core.checks import run_checks
from django.core.exceptions import ImproperlyConfigured
from django_bolt import BoltAPI, Router
from django_bolt.testing import TestClient

from apps.core.checks import api_keys_required_in_production
from apps.core.security import route_protection


@pytest.fixture
def with_keys(settings):
    settings.RAG = settings.RAG | {"API_KEYS": ["first-key", "second-key"]}


def build_client():
    router = Router(**route_protection())

    @router.get("/secret")
    async def secret() -> dict:
        return {"ok": True}

    api = BoltAPI()
    api.include_router(router)
    return TestClient(api)


@pytest.mark.usefixtures("with_keys")
@pytest.mark.parametrize(
    ("headers", "status"), [({}, 401), ({"X-API-Key": "wrong"}, 401), ({"X-API-Key": "second-key"}, 200)]
)
def test_configured_keys_are_required(headers, status):
    with build_client() as client:
        assert client.get("/secret", headers=headers).status_code == status


def test_without_keys_the_api_is_open():
    with build_client() as client:
        assert client.get("/secret").status_code == 200


def test_open_api_is_refused_in_production(settings):
    settings.DEBUG = False
    assert [error.id for error in api_keys_required_in_production(None)] == ["core.E001"]
    settings.RAG = settings.RAG | {"API_KEYS": ["key"]}
    assert api_keys_required_in_production(None) == []


@pytest.mark.django_db
def test_project_passes_system_checks():
    assert [message for message in run_checks() if message.is_serious() and message.id != "core.E001"] == []


def test_production_needs_a_secret_key(monkeypatch):
    import importlib

    import config.settings

    monkeypatch.setenv("DJANGO_DEBUG", "false")
    monkeypatch.setenv("DJANGO_SECRET_KEY", "")
    with pytest.raises(ImproperlyConfigured):
        importlib.reload(config.settings)
    monkeypatch.undo()
    importlib.reload(config.settings)
