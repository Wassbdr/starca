import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from rca_pipeline.cli import main

TOKEN = "s3cret-token"
START = 1700000000


class Prometheus(BaseHTTPRequestHandler):
    def do_GET(self):
        query = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
        self.server.seen.append(query)
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self.reply(401, b"Unauthorized")
        if query["query"] == "bad(":
            return self.reply(400, {"status": "error", "error": "parse error"})
        first, last, step = (int(query[k]) for k in ("start", "end", "step"))
        assert (last - first) // step < 11_000
        pods = {"empty": [], "cpu": ["cart-0", "order-0"], "mem": ["cart-0"]}[query["query"]]
        values = [[stamp, "1"] for stamp in range(first, last + 1, step)]
        result = [{"metric": {"pod": pod}, "values": values} for pod in pods]
        self.reply(200, {"status": "success", "data": {"result": result}})

    def reply(self, code, body):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

    def log_message(self, *args):
        pass


@pytest.fixture()
def server(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_TOKEN", raising=False)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Prometheus)
    httpd.seen = []
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    httpd.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def export(monkeypatch, tmp_path, url, queries, *options):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(queries))
    out = tmp_path / "incident.csv"
    argv = ["rca", "export", "--url", url, "--queries", str(path), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--start", str(START), *options])
    main()
    return out


def failure(monkeypatch, tmp_path, capsys, url, queries, *options):
    with pytest.raises(SystemExit) as exc:
        export(monkeypatch, tmp_path, url, queries, *options)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and TOKEN not in err
    return err


@pytest.mark.parametrize("by_header", [False, True])
def test_export_authenticates_and_names_missing_series(
    server, tmp_path, capsys, monkeypatch, by_header
):
    options = ["--header", f"Authorization: Bearer {TOKEN}", "--header", "X-Scope-OrgID: 1"]
    if not by_header:
        monkeypatch.setenv("PROMETHEUS_TOKEN", TOKEN)
        options = []
    out = export(monkeypatch, tmp_path, server.url, {"cpu": "cpu", "mem": "mem"}, *options)
    captured = capsys.readouterr()
    assert list(pd.read_csv(out).columns) == ["time", "cart_cpu", "order_cpu", "cart_mem"]
    assert "Warning: no mem series for order." in captured.err
    assert TOKEN not in captured.out + captured.err


def test_long_period_is_fetched_in_pieces(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_TOKEN", TOKEN)
    out = export(
        monkeypatch,
        tmp_path,
        server.url,
        {"cpu": "cpu"},
        "--step",
        "1",
        "--before",
        "12000",
        "--after",
        "12000",
    )
    frame = pd.read_csv(out)
    assert len(server.seen) == 3
    assert frame["time"].tolist() == list(range(START - 12000, START + 12001))


def test_iso_start(server, tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_TOKEN", TOKEN)
    export(monkeypatch, tmp_path, server.url, {"cpu": "cpu"}, "--start", "2023-11-14T22:13:20Z")
    assert server.seen[0]["start"] == str(START - 600)


@pytest.mark.parametrize(
    "queries,message",
    [({"cpu": "bad("}, "rejected the cpu query: parse error"), ({"cpu": "empty"}, "No series")],
)
def test_query_errors(server, tmp_path, capsys, monkeypatch, queries, message):
    monkeypatch.setenv("PROMETHEUS_TOKEN", TOKEN)
    assert message in failure(monkeypatch, tmp_path, capsys, server.url, queries)


def test_access_refused(server, tmp_path, capsys, monkeypatch):
    err = failure(monkeypatch, tmp_path, capsys, server.url, {"cpu": "cpu"})
    assert "HTTP 401" in err and "PROMETHEUS_TOKEN" in err


def test_nothing_listens(tmp_path, capsys, monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://user:{TOKEN}@127.0.0.1:{port}"
    err = failure(monkeypatch, tmp_path, capsys, url, {"cpu": "cpu"})
    assert "Cannot reach Prometheus" in err and "--url" in err


@pytest.mark.parametrize("header", [f"Bearer {TOKEN}", f"Authorization: {TOKEN}\nX: 1"])
def test_malformed_header_is_not_printed(tmp_path, capsys, monkeypatch, header):
    err = failure(
        monkeypatch, tmp_path, capsys, "http://127.0.0.1:9", {"cpu": "cpu"}, "--header", header
    )
    assert "--header number 1" in err
