"""This plugin's answers against ai-serve's own rules for plugin answers (ai-serve docs/contracts/plugins.md): the
gateway's checks (backend/plugins/contracts.py) must read every catalog entry, the status and the install list
completely -- so a change here can't silently break the gateway, released or not.

The rules come from a checkout of ai-serve: AI_SERVE_CORE (the CI checks it out), else ../ai-serve-ui or ../ai-serve
next to this plugin, or the repository this plugin is bundled in. Without one the test is skipped."""
import importlib.util
import json
import os
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

HERE = pathlib.Path(__file__).resolve().parent.parent


def _core():
    for c in (os.environ.get("AI_SERVE_CORE"), HERE.parent / "ai-serve-ui", HERE.parent / "ai-serve", HERE.parent.parent):
        if c and (pathlib.Path(c) / "backend" / "plugins" / "contracts.py").is_file():
            return pathlib.Path(c)
    return None


CORE = _core()
pytestmark = pytest.mark.skipif(CORE is None, reason="no ai-serve checkout (AI_SERVE_CORE) to take the rules from")


def _contracts():
    spec = importlib.util.spec_from_file_location("ai_serve_plugin_contracts", CORE / "backend" / "plugins" / "contracts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod             # dataclasses look their module up while it loads
    spec.loader.exec_module(mod)
    return mod


MANIFEST = json.loads((HERE / "llama-serve.service.json").read_text())
CASES = [(cap, ep, path) for cap, decl in MANIFEST["provides"].items() for ep, path in decl.items()
         if ep in ("catalog", "status", "install")]

# --- how this plugin's app is made for a test (the only part that differs between plugins) ---------------------
def make_app(tmp_path, monkeypatch):
    from stt_serve import app as app_module
    return app_module.create_app()


@pytest.mark.parametrize("cap,ep,path", CASES, ids=[f"{c}.{e}" for c, e, _ in CASES])
def test_answer_is_read_completely(cap, ep, path, tmp_path, monkeypatch):
    C = _contracts()
    with TestClient(make_app(tmp_path, monkeypatch), client=("127.0.0.1", 50000)) as client:
        r = client.get(path)
    assert r.status_code == 200, r.text
    raw = r.json()
    if ep == "catalog":
        key = C.CAPABILITIES[cap]["list"]
        entries, errors = C.normalize_catalog(cap, MANIFEST["id"], raw)
        assert not errors, errors
        assert [e["id"] for e in entries] == [i["id"] for i in raw[key]], "entries dropped by the gateway's rules"
    elif ep == "status":
        st = C.normalize_status(raw)
        assert st["busy"] is (raw.get("busy") is True) and len(st["workers"]) == len(raw.get("workers") or [])
    else:
        items, errors = C.normalize_install(raw)
        assert not errors, errors
        assert [i["id"] for i in items] == [i["id"] for i in raw["items"]]
