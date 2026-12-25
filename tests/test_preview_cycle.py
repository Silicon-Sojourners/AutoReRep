"""Exercise the read-only desktop preview without an application or model."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("playwright.sync_api")
from tools import preview_cycle as preview

BASE = "http://127.0.0.1:4396/"


def response(status, **data):
    return SimpleNamespace(status=status, ok=status == 200, json=lambda: data)


def test_preview_prefers_native_and_honors_legacy_ids():
    client = Mock()
    client.get.side_effect = [
        response(200, id="A", project={"registered": True}),
        response(404),
        response(200, id="B", project={"id": "study"}),
    ]
    for rid in ["A", "B"]:
        study = preview.read_study(client, BASE, rid)
        assert not preview.is_notebook(study)
    assert [call.args[0] for call in client.get.call_args_list] == [
        BASE + "api/runs/A",
        BASE + "api/runs/B",
        BASE + "api/projects/runs/B",
    ]
    assert all(call.kwargs["max_redirects"] == 0 for call in client.get.call_args_list)
    assert preview.is_notebook({"engine": "openlab", "lab": {"kind": "taskbench"}})


def test_preview_does_not_mask_server_errors_or_use_the_wrong_run():
    client = Mock()
    client.get.side_effect = [response(503), response(200, id="B")]
    with pytest.raises(ValueError, match="503"):
        preview.read_study(client, BASE, "A")
    with pytest.raises(ValueError, match="Unexpected"):
        preview.read_study(client, BASE, "A")
    assert client.get.call_count == 2


def test_preview_rejects_writes_and_other_origins():
    get = SimpleNamespace(method="GET", url=BASE + "api/runs/A")
    assert preview.allowed_request(BASE, get)
    for method in ("POST", "PATCH", "DELETE", "PUT"):
        assert not preview.allowed_request(
            BASE, SimpleNamespace(method=method, url=get.url)
        )
    assert not preview.allowed_request(
        BASE, SimpleNamespace(method="GET", url="http://127.0.0.1:43960/")
    )
