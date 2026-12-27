import json

import pytest
from django.conf import settings

from apps.core.errors import ReasoningError
from apps.rag import engine
from apps.rag.architectures import ARCHITECTURES

pytestmark = pytest.mark.django_db(databases=["default", "analytics"])


def test_health(client):
    body = client.get("/api/health").json()
    assert body == {"status": "ok", "reasoner": "local", "collections": 1, "documents": 31}


def test_architectures_describe_themselves_with_a_diagram(client):
    body = client.get("/api/architectures").json()
    assert [a["slug"] for a in body] == list(ARCHITECTURES)
    assert all(a["use_cases"] and "graph TD" in a["diagram"] for a in body)
    # Mermaid cannot draw a node that is named like one of its keywords.
    keywords = {"graph", "subgraph", "end", "class", "click", "style", "default", "direction"}
    assert not any(keywords & set(a.graph.nodes) for a in ARCHITECTURES.values())
    assert client.get("/api/architectures/self").json()["name"] == "Self-RAG"
    assert client.get("/api/architectures/other").status_code == 404


@pytest.mark.parametrize("slug", ARCHITECTURES)
def test_every_architecture_answers_over_http(client, slug):
    response = client.post(f"/api/rag/{slug}/query", json={"question": "How long is parental leave?"})
    body = response.json()
    assert response.status_code == 200
    assert "18 weeks" in body["answer"]
    assert body["citations"][0]["title"] == "Halcyon Employee Handbook"
    assert body["trace"]
    assert client.get(f"/api/runs/{body['id']}").json() == body


@pytest.mark.parametrize(
    ("path", "payload", "status"),
    [
        ("rag/other/query", {"question": "Hi"}, 404),
        ("rag/other/stream", {"question": "Hi"}, 404),
        ("rag/naive/query", {"question": "Hi", "collection": "missing"}, 404),
        ("rag/naive/stream", {"question": "Hi", "collection": "missing"}, 404),
        ("rag/naive/query", {}, 422),
        ("rag/naive/query", {"question": ""}, 422),
        ("rag/naive/query", {"question": "x" * 2001}, 422),
        ("rag/naive/query", {"question": "Hi", "top_k": 0}, 422),
        ("rag/modular/query", {"question": "Hi", "modules": ["email"]}, 422),
        ("rag/modular/query", {"question": "Hi", "modules": []}, 422),
        ("compare", {"question": "Hi", "architectures": ["other"]}, 422),
    ],
)
def test_bad_requests_get_a_clear_status(client, path, payload, status):
    response = client.post(f"/api/{path}", json=payload)
    assert response.status_code == status
    assert response.json()["detail"]


def test_filters_reach_the_search(client):
    payload = {"question": "Which transactions need enhanced due diligence?", "filters": {"year": 2022}}
    assert "15,000 euros" in client.post("/api/rag/naive/query", json=payload).json()["answer"]


def read_events(response):
    blocks = [block.splitlines() for block in response.text.strip().split("\n\n")]
    return [
        (lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))) for lines in blocks
    ]


def test_stream_sends_steps_then_the_answer(client):
    response = client.post("/api/rag/corrective/stream", json={"question": "What does clause 11.2 say?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_events(response)
    assert [name for name, _ in events] == ["step"] * 6 + ["answer"]
    assert events[2][1]["step"] == "correct"
    assert "five years" in events[-1][1]["answer"]


def fail(*args, **kwargs):
    raise ReasoningError("The language model request failed: Timeout.")


def test_a_failing_model_gives_a_502_and_an_error_event(client, monkeypatch):
    monkeypatch.setattr("apps.reasoning.local.LocalReasoner.answer", fail)
    question = {"question": "How long is parental leave?"}
    response = client.post("/api/rag/naive/query", json=question)
    assert (response.status_code, response.json()["detail"]) == (
        502,
        "The language model request failed: Timeout.",
    )
    events = read_events(client.post("/api/rag/naive/stream", json=question))
    assert [name for name, _ in events] == ["step", "error"]


def test_compare_returns_one_answer_per_architecture(client):
    payload = {
        "question": "What is the warranty on the HX-900 pump?",
        "architectures": ["naive", "corrective", "self"],
    }
    body = client.post("/api/compare", json=payload).json()
    assert [(run["architecture"], run["answered"]) for run in body] == [
        ("naive", False),
        ("corrective", False),
        ("self", False),
    ]


def test_runs_can_be_listed_by_architecture(client):
    for slug in ("naive", "graph", "naive"):
        engine.answer_question(slug, "How long is parental leave?")
    assert [r["architecture"] for r in client.get("/api/runs").json()] == ["naive", "graph", "naive"]
    assert len(client.get("/api/runs", params={"architecture": "naive", "limit": 1}).json()) == 1
    assert client.get("/api/runs/0").status_code == 404


def test_document_lifecycle(client):
    created = client.post("/api/collections", json={"slug": "menus", "name": "Menus"})
    assert created.status_code == 201
    assert client.post("/api/collections", json={"slug": "menus", "name": "Again"}).status_code == 409

    files = {
        "file": ("menu.md", b"# Canteen\n\nThe canteen serves lentil soup on Friday.\n", "text/markdown")
    }
    uploaded = client.post(
        "/api/collections/menus/documents", files=files, data={"metadata": '{"domain": "hr"}'}
    )
    assert uploaded.status_code == 201
    document = uploaded.json()
    assert (document["title"], document["source"], document["metadata"]) == (
        "Canteen",
        "menu.md",
        {"domain": "hr"},
    )
    assert client.get("/api/collections/menus/documents").json() == [document]

    ask = {"question": "What does the canteen serve on Friday?", "collection": "menus"}
    assert "lentil soup" in client.post("/api/rag/naive/query", json=ask).json()["answer"]

    assert client.delete(f"/api/documents/{document['id']}").status_code == 204
    assert client.delete(f"/api/documents/{document['id']}").status_code == 404
    assert client.post("/api/rag/naive/query", json=ask).json()["answered"] is False

    assert client.delete("/api/collections/menus").status_code == 204
    assert client.delete("/api/collections/menus").status_code == 404
    assert client.post("/api/rag/naive/query", json=ask).status_code == 404


@pytest.mark.parametrize(
    ("name", "content", "metadata", "status"),
    [
        ("tool.exe", b"MZ", "{}", 415),
        ("broken.pdf", b"not a pdf", "{}", 422),
        ("empty.md", b"", "{}", 422),
        ("ok.md", b"# Fine", "[1, 2]", 422),
        ("ok.md", b"# Fine", '{"nested": {"a": 1}}', 422),
    ],
)
def test_bad_uploads_get_a_clear_status(client, name, content, metadata, status):
    response = client.post(
        "/api/collections/demo/documents",
        files={"file": (name, content, "text/plain")},
        data={"metadata": metadata},
    )
    assert response.status_code == status
    assert response.json()["detail"]


def test_oversized_uploads_are_refused(client):
    content = b"x" * (settings.MAX_UPLOAD_BYTES + 1)
    response = client.post(
        "/api/collections/demo/documents", files={"file": ("big.txt", content, "text/plain")}
    )
    assert response.status_code in {413, 422}


def test_graph_can_be_explored(client):
    body = client.get("/api/collections/demo/graph", params={"entity": "ACC-1042", "hops": 1}).json()
    assert {n["name"] for n in body["nodes"]} == {"ACC-1042", "ACC-3310", "Larkfield Trading", "DEV-88"}
    assert {
        "source": "ACC-1042",
        "target": "ACC-3310",
        "kind": "TRANSFERRED_TO",
        "detail": "48,000 dollars",
    } in body["edges"]
    assert client.get("/api/collections/demo/graph", params={"entity": "Nobody"}).status_code == 404


def test_expensive_routes_are_rate_limited(client):
    codes = [
        client.post("/api/compare", json={"question": "Hi", "architectures": ["naive"]}).status_code
        for _ in range(8)
    ]
    assert codes[0] == 200
    assert 429 in codes
