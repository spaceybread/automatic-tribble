import json
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.testclient import TestClient
from studio import server as S


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "BOOKS", tmp_path)
    return TestClient(Starlette(routes=S.app.routes, middleware=[Middleware(S.Guard)]), base_url=f"http://127.0.0.1:{S.PORT}")


H = {"X-Token": S.TOKEN}
def test_needs_the_token(web): assert web.get("/api/catalog").status_code == 403 and web.get("/api/catalog", headers={"X-Token": "x"}).status_code == 403
def test_refuses_other_hosts(web): assert web.get("/api/catalog", headers={**H, "Host": "evil.example"}).status_code == 403
def test_refuses_other_origins(web): assert web.get("/api/catalog", headers={**H, "Origin": "http://evil.example"}).status_code == 403
def test_socket_refuses_other_origins(web):
    with pytest.raises(Exception):
        with web.websocket_connect("/api/ws", headers={"Origin": "http://evil.example"}) as w: w.receive_text()
def test_notebook_round_trip(web):
    cells = [{"type": "markdown", "source": "# Hi"}, {"type": "code", "source": "1+1", "blocks": {"a": 1}, "outputs": [{"output_type": "stream", "name": "stdout", "text": "2"}]}]
    assert web.put("/api/notebooks/a b.ipynb", headers=H, content=json.dumps({"cells": cells})).status_code == 200
    got = web.get("/api/notebooks/a b.ipynb", headers=H).json()["cells"]
    assert [c["source"] for c in got] == ["# Hi", "1+1"] and got[1]["blocks"] == {"a": 1} and got[1]["outputs"][0]["text"] == "2"
@pytest.mark.parametrize("n", ["../x.ipynb", ".x.ipynb", "x.py", "a/b.ipynb", "a\\b.ipynb"])
def test_notebook_names_stay_in_the_folder(n):
    with pytest.raises(ValueError): S.book(n)
