import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from jarvis.web.server import WebApp, make_handler


@pytest.fixture
def server(config):
    app = WebApp(config, mode="offline")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    app.assistant.close()


def post(url, data):
    req = urllib.request.Request(
        url, json.dumps(data).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def test_index_and_chat(server):
    with urllib.request.urlopen(server + "/") as resp:
        assert b"J.A.R.V.I.S." in resp.read()
    data = post(server + "/api/chat", {"message": "what is 2 plus 2"})
    assert data["reply"] == "4"
    assert data["tools"][0]["name"] == "calculate"
    with urllib.request.urlopen(server + "/api/stats") as resp:
        assert json.loads(resp.read())["turns"] == 2


def test_actions_need_the_allow_flag(server):
    data = post(server + "/api/chat", {"message": "open youtube"})
    assert data["reply"] == "Okay, I won't do that."


def test_bad_request(server):
    req = urllib.request.Request(
        server + "/api/chat", b"not json", {"Content-Type": "application/json"}
    )
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req)
    assert err.value.code == 400


def status(url, data=None, headers=None):
    req = urllib.request.Request(url, data, headers or {})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status
    except urllib.error.HTTPError as err:
        return err.code


def test_cross_site_requests_are_rejected(server):
    body = json.dumps({"message": "remember that x", "allow_actions": True}).encode()
    port = server.rsplit(":", 1)[1]
    evil = {"Origin": "https://evil.example", "Content-Type": "application/json"}
    assert status(server + "/api/chat", body, evil) == 403
    assert status(server + "/api/chat", body, {"Content-Type": "text/plain"}) == 415
    assert status(server + "/api/stats", headers={"Host": f"attacker.example:{port}"}) == 403
    own = {"Origin": f"http://localhost:{port}", "Content-Type": "application/json"}
    assert status(server + "/api/chat", body, own) == 200
    with urllib.request.urlopen(server + "/api/stats") as resp:
        assert json.loads(resp.read())["memories"] == 1
