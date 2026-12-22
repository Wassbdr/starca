"""Export Prometheus range queries to the CSV layout read by `rca rank`.

Each query must return one series per service. The label named by --label
becomes the service name and the query's key becomes the metric suffix.

A token in PROMETHEUS_TOKEN is sent as a Bearer token.

example:
  rca export --url http://localhost:9090 --namespace shop --start 2023-11-14T22:23:20Z
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pandas as pd
import requests

from rca_pipeline.timeline import parse_start

# Prometheus refuses a range query that would return more points than this per series.
MAX_POINTS = 11_000
HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")

# cAdvisor and kube-state-metrics names; replace them if your stack differs.
DEFAULT_QUERIES = {
    "cpu": 'sum by (pod) (rate(container_cpu_usage_seconds_total{namespace="NAMESPACE",container!=""}[1m]))',
    "mem": 'sum by (pod) (container_memory_working_set_bytes{namespace="NAMESPACE",container!=""})',
    "diskio": 'sum by (pod) (rate(container_fs_writes_bytes_total{namespace="NAMESPACE"}[1m]))',
    "socket": 'sum by (pod) (container_sockets{namespace="NAMESPACE"})',
}


POD_SUFFIX = re.compile(r"-(?:[a-z0-9]{5,10}-[a-z0-9]{5}|[0-9]+)$")


def service_of(labels: dict[str, str], label: str) -> str:
    """Label value as a service name: Deployment and StatefulSet pod suffixes and underscores removed."""
    name = labels.get(label, "")
    if label == "pod":
        name = POD_SUFFIX.sub("", name)
    return name.replace("_", "-")


def to_frame(results: dict[str, list[dict]], label: str = "pod") -> pd.DataFrame:
    """One row per timestamp and one `service_metric` column per series.

    Series of pods that map to the same service are summed. Gaps are filled
    forward, then with zero, as `rca rank` expects complete columns.
    """
    columns: dict[str, pd.Series] = {}
    for metric, series in sorted(results.items()):
        for item in series:
            service = service_of(item["metric"], label)
            if not service:
                continue
            values = pd.Series(
                {int(float(stamp)): float(value) for stamp, value in item["values"]}, dtype=float
            )
            name = f"{service}_{metric}"
            columns[name] = columns[name].add(values, fill_value=0.0) if name in columns else values
    if not columns:
        raise ValueError(f"No series carries the label {label!r}; check the queries and --label.")
    frame = pd.DataFrame(columns).sort_index().ffill().fillna(0.0)
    frame.insert(0, "time", frame.index)
    return frame.reset_index(drop=True)


def parse_headers(given: list[str], token: str | None) -> dict[str, str]:
    """Request headers from --header and PROMETHEUS_TOKEN. Errors never show a value."""
    headers = {}
    for position, header in enumerate(given, 1):
        name, separator, value = header.partition(":")
        if not separator or not HEADER_NAME.fullmatch(name.strip()) or not _sendable(value):
            raise ValueError(f"Write --header number {position} as 'Name: value' on one line.")
        headers[name.strip()] = value.strip()
    token = (token or "").strip()
    if token and not any(name.lower() == "authorization" for name in headers):
        if not _sendable(token):
            raise ValueError("Set PROMETHEUS_TOKEN to the token alone, on one line.")
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _sendable(value: str) -> bool:
    text = value.strip()
    return bool(text) and text.isascii() and text.isprintable()


def _without_password(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]))


def _spans(start: int, end: int, step: int) -> list[tuple[int, int]]:
    """Consecutive ranges of at most MAX_POINTS samples that cover start to end."""
    reach = (MAX_POINTS - 1) * step
    return [(low, min(low + reach, end)) for low in range(start, end + 1, reach + step)]


def _query(url: str, metric: str, params: dict, headers: dict[str, str], timeout: int) -> list:
    shown = _without_password(url)
    try:
        response = requests.get(
            f"{url.rstrip('/')}/api/v1/query_range",
            params=params,
            headers=headers,
            timeout=timeout,
            # A redirect would carry custom headers to a host the user did not name.
            allow_redirects=False,
        )
    except requests.Timeout:
        raise ValueError(
            f"Prometheus at {shown} did not answer in {timeout} s: export a shorter period, "
            "raise --step or raise --timeout."
        ) from None
    except requests.RequestException as exc:
        raise ValueError(
            f"Cannot reach Prometheus at {shown} ({type(exc).__name__}): check --url, that the "
            "server runs and that any port-forward is open."
        ) from None
    if response.status_code in (401, 403):
        raise ValueError(
            f"Prometheus at {shown} refused access (HTTP {response.status_code}): set "
            "PROMETHEUS_TOKEN, or pass --header 'Authorization: Bearer ...' with a token that "
            "may read metrics."
        )
    if 300 <= response.status_code < 400:
        raise ValueError(
            f"{shown} redirects (HTTP {response.status_code}): pass the final URL to --url."
        )
    try:
        payload = response.json()
        status = payload.get("status")
    except (ValueError, AttributeError):
        payload, status = {}, None
    if status == "error":
        raise ValueError(
            f"Prometheus rejected the {metric} query: {payload.get('error', payload)}. "
            "Fix it in --queries, or check --step and the period."
        )
    if response.status_code >= 400 or status != "success":
        raise ValueError(
            f"{shown} did not answer like Prometheus (HTTP {response.status_code}): "
            "--url must be the base URL, without /api/v1."
        )
    return payload["data"]["result"]


def fetch(
    url: str,
    queries: dict[str, str],
    start: int,
    end: int,
    step: int,
    timeout: int = 30,
    headers: dict[str, str] | None = None,
) -> dict:
    results = {}
    for metric, query in queries.items():
        results[metric] = [
            series
            for low, high in _spans(start, end, step)
            for series in _query(
                url,
                metric,
                {"query": query, "start": low, "end": high, "step": step},
                headers or {},
                timeout,
            )
        ]
    return results


def missing_series(results: dict[str, list[dict]], label: str) -> list[str]:
    """One line per metric that some exported service has no series for."""
    found = {
        metric: {service_of(item["metric"], label) for item in series} - {""}
        for metric, series in results.items()
    }
    services = set().union(*found.values()) if found else set()
    lines = []
    for metric, present in sorted(found.items()):
        absent = sorted(services - present)
        if absent:
            names = ", ".join(absent[:5]) + (f" and {len(absent) - 5} more" * (len(absent) > 5))
            lines.append(f"Warning: no {metric} series for {names}.")
    return lines


def _start_time(value: str) -> int:
    start = int(parse_start(value, np.array([1e9])))
    if start >= 1e11:
        raise ValueError("Give --start in Unix seconds, not milliseconds.")
    return start


def _load_queries(path: Path | None, namespace: str) -> dict[str, str]:
    queries = DEFAULT_QUERIES
    if path:
        try:
            queries = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Write valid JSON in {path}: {exc}") from None
        if not (
            isinstance(queries, dict)
            and queries
            and all(isinstance(query, str) for query in queries.values())
        ):
            raise ValueError(f"Write {path} as an object mapping a metric suffix to PromQL.")
    return {metric: query.replace("NAMESPACE", namespace) for metric, query in queries.items()}


def _export(args: argparse.Namespace) -> None:
    if args.step < 1 or args.before < 0 or args.after < 0:
        raise ValueError("Set --step to 1 or more, and --before and --after to 0 or more.")
    headers = parse_headers(args.header, os.environ.get("PROMETHEUS_TOKEN"))
    queries = _load_queries(args.queries, args.namespace)
    start = _start_time(args.start)
    results = fetch(
        args.url,
        queries,
        start - args.before,
        start + args.after,
        args.step,
        args.timeout,
        headers,
    )
    if not any(results.values()):
        raise ValueError(
            "No series matched: check --namespace, --start, --queries and that Prometheus "
            "still holds that period."
        )
    frame = to_frame(results, args.label)
    for line in missing_series(results, args.label):
        print(line, file=sys.stderr)
    frame.to_csv(args.output, index=False)
    print(
        f"Wrote {args.output}: {len(frame)} rows, {frame.shape[1] - 1} series. "
        f"Rank with: rca rank {args.output} --start {start}"
    )


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--url", required=True, help="Prometheus base URL, for example http://localhost:9090."
    )
    parser.add_argument(
        "--start",
        "--incident-start",
        required=True,
        metavar="TIME",
        help="Incident start: Unix seconds or an ISO 8601 date (UTC if it has no offset).",
    )
    parser.add_argument(
        "--before", type=int, default=600, help="Seconds exported before the start (default 600)."
    )
    parser.add_argument(
        "--after", type=int, default=600, help="Seconds exported from the start (default 600)."
    )
    parser.add_argument(
        "--step",
        type=int,
        default=15,
        help="Seconds between samples; use the scrape interval (default 15).",
    )
    parser.add_argument(
        "--namespace",
        default="default",
        help="Replaces NAMESPACE in the queries (default: default).",
    )
    parser.add_argument("--label", default="pod", help="Label that names a service (default: pod).")
    parser.add_argument("--queries", type=Path, help="JSON file mapping a metric suffix to PromQL.")
    parser.add_argument(
        "--header",
        action="append",
        default=[],
        metavar="'NAME: VALUE'",
        help="Header sent with each request, such as an Authorization one; repeatable.",
    )
    parser.add_argument(
        "--timeout", type=int, default=30, help="Seconds allowed per request (default 30)."
    )
    parser.add_argument(
        "--output", type=Path, default=Path("incident.csv"), help="CSV file to write."
    )
    args = parser.parse_args(argv)
    try:
        _export(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
