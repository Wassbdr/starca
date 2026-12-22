import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def script():
    spec = importlib.util.spec_from_file_location("demo_predict", ROOT / "scripts/demo_predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_service_accepts_the_demo_request(script, serve_module, monkeypatch):
    serve = serve_module
    monkeypatch.setattr(serve, "BUNDLE_PATH", None)
    monkeypatch.setattr(serve, "_BUNDLE", None)
    monkeypatch.setattr(serve, "_RANKER", None)
    incident = json.loads((ROOT / "examples/sockshop_demo/incident.json").read_text())
    with TestClient(serve.app) as client:
        body = script.build_request(incident, client.get("/info").json())
        response = client.post("/predict", json={**body, "top_k": 14})
    assert response.status_code == 200, response.text
    assert incident["true_root_cause"] in [c["service"] for c in response.json()["candidates"]]


def test_bundle_service_still_gets_the_tensor(script):
    incident = {"window": [[[1]]], "services": ["a"], "features": ["cpu"], "other": 1}
    assert script.build_request(incident, {"config": {}}) == {
        "window": [[[1]]],
        "services": ["a"],
        "features": ["cpu"],
    }
