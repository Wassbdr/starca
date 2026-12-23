# Rank an incident from your own metrics

Export timestamps and numeric readings to CSV. Use one row per timestamp, a `time` column, and one `service_metric` column per signal. Use a hyphen inside service names; the first underscore separates the service from its metric. Timestamps must use the same units as the incident start. Include a normal period before the start and readings at or after it. Do not export service identifiers that contain personal data.

```sh
rca rank examples/incident.csv --inject-time 1700000002 --top-k 2
rca rank examples/incident.csv --inject-time 1700000002 --json
rca rank examples/incident.csv --inject-time 1700000002 --method nsigma
```

`--start` is another name for `--inject-time`. It takes a Unix time in the units of the `time` column, or an ISO 8601 date such as `2023-11-14T22:13:22Z` (read as UTC if it has no offset) when that column holds Unix seconds, Unix milliseconds or ISO 8601 dates.

Without a start, and without an `inject_time.txt`, `rca rank` estimates it from the metrics, prints `Incident start estimated at ...; pass --start to set it. This estimate is often wrong: ...` on standard error, and ranks. The estimate is the time at which the five sharpest series change mean or variance most; it is often far off, so pass the start when you know it. On the 360 RE2 and RE3 cases (about 24 minutes each, with the start in the middle) it was within 60 seconds in 49% of cases, and the first service was the right one in 49% of cases with the estimate against 84% with the true start. A start you give is used as it is. With Unix times, `rca rank` also ranks with the start 60 seconds earlier and later, and prints `start time matters: 60 s earlier puts X first` when that changes the first service. In Python, `rank()` does the same through `RankingWarning`, and `estimate_start(frame)` returns the estimate.

`--method` chooses the ranking: `sta` (default) is the packaged model, `nsigma` and `baro` follow the `nsigma` and `robust_scorer` rules of [fse-baro](https://github.com/phamquiluan/baro) 0.2.2 on the same window. In Python, pass `method=`. Their scores are not on the same scale as `sta` scores. They skip metrics that are constant before or after the start, so a service can be missing from their ranking.

With `sta`, a last line says whether nsigma puts the same service first: `nsigma agrees`, or `nsigma puts X first: check both`. With `--json` this line goes to standard error and the output stays a list.

To reuse a timestamp, put it in an adjacent `inject_time.txt`. A case directory may contain RCAEval `metrics.json`, `metrics.parquet` (install the `data` extra), `data.csv`, or `metrics.csv`.

```python
from rca_pipeline import rank

for candidate in rank("examples/incident.csv", inject_time=1700000002, top_k=2):
    print(candidate.rank, candidate.service, candidate.score)
```

Each candidate says why: up to three of its measured metrics, the most deviated first, and up to three that were flat before the start. The `Why` column shows the first one and the first that was flat before the start, such as `cpu 0.18 -> peak 0.81 (+63 sd)`: the median before the start, the farthest reading after the start, and how far that reading lies from the mean before it, in standard deviations of the period before. JSON keeps the median from the start on in `after` and gives the farthest reading in `peak`. `--json`, the Python `reasons` field and the `/predict` response list all of them with their direction, `up` or `down`. A metric that was flat before the start and then left that level has no scale: it comes after the others, as `mem 5 -> peak 50 (flat before)` in the text and with a `null` deviation in JSON, and it does not change the score. Other metrics that stay constant before or after the start are not listed.

Scores are relative to this incident, not probabilities. Check the leading service against deployment changes, errors, and upstream dependencies. If the root service has no metric in the export, the model cannot return it.

`rca rank -` reads the CSV from standard input, `rca --version` prints the version, and `rca <command> --help` explains each option.

## Warnings

`rca rank` still ranks, and exits 0, but prints a warning on standard error (in Python, a `RankingWarning`) when:

- columns such as `shop_cart_cpu` and `shop_redis_cpu` are all filed under `shop`, because the first underscore ends the service name;
- no series moves beyond what noise alone can reach, `sqrt(2 ln(2 n))` standard deviations over the `n` readings after the start (about 5 for 100,000);
- every value of a service is missing;
- there are fewer than 10 samples before or from the start.

A column that holds text stops the ranking, and the error names it.

## From Prometheus

`rca export` (also `python -m rca_pipeline.prom_export`) runs one range query per metric and writes that CSV. It needs a Prometheus URL and the incident start, in Unix seconds or ISO 8601:

```sh
rca export --url http://localhost:9090 --namespace shop \
    --start 1700000600 --before 600 --after 600 --step 15 --output incident.csv
rca rank incident.csv --start 1700000600
```

The default queries read cAdvisor series (`container_cpu_usage_seconds_total`, `container_memory_working_set_bytes`, `container_fs_writes_bytes_total`, `container_sockets`) grouped by `pod`. Deployment and StatefulSet pod suffixes are removed, so `checkout-7d9f8c6b5-abcde` becomes `checkout` and replicas of one service are summed.

Your own queries go in a JSON file passed with `--queries`. Each key is a metric suffix and each query must return one series per service under the label given by `--label`. `NAMESPACE` in a query is replaced by `--namespace`. The model was fitted on the suffixes `cpu`, `mem`, `diskio`, `socket`, `workload`, `latency` and `error`; series with other suffixes only feed the change prior.

```json
{
  "cpu": "sum by (service) (rate(container_cpu_usage_seconds_total{namespace=\"NAMESPACE\"}[1m]))",
  "latency": "histogram_quantile(0.9, sum by (service, le) (rate(http_request_duration_seconds_bucket[1m])))",
  "error": "sum by (service) (rate(http_requests_total{code=~\"5..\"}[1m]))"
}
```

```sh
rca export --url http://localhost:9090 --queries queries.json \
    --label service --start 1700000600
```

Behind authentication, set `PROMETHEUS_TOKEN` (sent as a Bearer token) or pass `--header 'Name: value'` as often as needed; values are never printed, but a command line is visible to other users of the machine, so prefer the variable. Redirects are not followed. A period longer than 11,000 samples per series is fetched in several requests. A service that lacks a series for one of the metrics is named in a warning.

Set `--step` to the scrape interval. Export at least a few minutes on each side of the start: the ranker compares each series with its own level before the incident. Check that the incident start and the Prometheus timestamps are both in seconds.

## HTTP

Start the default model with `docker compose up --build -d` or install the `serve` extra and run `uvicorn serving.serve:app` from the checkout. Send the same metrics in column-oriented JSON:

```sh
curl --fail-with-body http://localhost:8080/predict \
  -H 'Content-Type: application/json' --data-binary @examples/incident_request.json
```

Use `GET /ready` to check model readiness and `GET /info` for its version. A directory passed via `MODEL_BUNDLE` overrides the packaged model and keeps the older tensor request contract.
