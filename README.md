# starca: STA Root-Cause Analysis & Kubernetes MLOps

When one microservice fails, the services around it start failing too, and alerts fire everywhere. starca reads the metrics recorded around the incident and ranks the services by how likely each one is to be the origin.

It uses a graph neural network in two steps (Select-Then-Analyze, STA): it first picks k suspect services, then analyzes only their subgraph, for a theoretical cost of O(N+k²) instead of O(N²). It comes with its MLOps pipeline: FastAPI and Prometheus serving, an MLflow `@champion`/`@challenger` registry with manual promotion, drift detection and a Helm chart.

On 375 public rankings per system (RCAEval `RE1`, 125 incidents, 3 seeds, grouped cross-validation), the right service comes first with an `AC@1` of 0.819 to 0.939, against 0.592 to 0.856 for the best reference method on each system ([table](#measured-results-and-limits), [source](benchmarks/results.md)). The ranker measured here is STA plus a statistical change score.

![STA and BARO rank a public RCAEval incident](showcase/demo.gif)

## Quickstart

You need Python 3.9 to 3.12 (the pinned `torch==2.2.2` has no wheel for later versions), on Linux. No GPU, API key or private data. The install downloads PyTorch for CPU and takes a few minutes.

```sh
git clone https://github.com/Wassbdr/starca && cd starca
python3 -m venv .venv          # or python3.12 -m venv .venv
make install PYTHON=.venv/bin/python INSTALL_TARGET=".[serve]"
.venv/bin/rca rank examples/incident.csv --inject-time 1700000002
```

Expected output:

```
Rank  Service  Score
   1  checkout  10.4631
   2  catalogue  -8.5836
```

This small example only shows the input format. To serve the same model over HTTP:

```sh
.venv/bin/uvicorn serving.serve:app --port 8080
# in another terminal
curl -s http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d @examples/incident_request.json
```

With Docker, `docker compose up -d` starts the API (:8080) and Prometheus (:9090). Add `--profile mlflow` for a local MLflow registry (:5000) used by [`rca_pipeline/promote.py`](rca_pipeline/promote.py). To rank your own metrics, follow the [tutorial](docs/tutorial.md).

## MLOps architecture

Built during an AIOps research internship at Devoteam (Devoteam Research, Cloud Autonome axis), where it is used internally with the early-warning companion [`ewat`](https://github.com/Wassbdr/ewat). "Production" here means a shadow deployment on an internal 9-node RKE2 Kubernetes cluster. There are no external users.

```mermaid
flowchart LR
    A["Kubernetes Metrics & Chaos Mesh<br/>(k8s/chaos/)"] --> B["STA Training & Optuna HPO<br/>(rca_pipeline/)"]
    B --> C["MLflow Registry<br/>(@challenger)"]
    C --> D{"Human Promotion Gate<br/>(rca_pipeline/promote.py)"}
    D -->|"@champion"| E["FastAPI Serving<br/>/predict, /ready, /metrics"]
    E --> F["Prometheus & Grafana SLOs<br/>(deploy/grafana/)"]
    E --> G["ADWIN & Evidently Drift<br/>(rca_pipeline/drift_detector.py)"]
```

- **Inference API & observability ([`serving/serve.py`](serving/serve.py)):** FastAPI service exposing `POST /predict`, Kubernetes `/health` and `/ready` probes, structured `x-request-id` JSON logs, and Prometheus metrics (`rca_predictions_total`, `rca_predict_latency_seconds`, `rca_model_info`), paired with [`deploy/grafana/rca-model-slo.json`](deploy/grafana/rca-model-slo.json) and [`deploy/prometheus/prometheus.yml`](deploy/prometheus/prometheus.yml).
- **Registry & human promotion gate ([`rca_pipeline/promote.py`](rca_pipeline/promote.py), [`deploy/mlflow/mlflow.yaml`](deploy/mlflow/mlflow.yaml)):** compares `@challenger` against `@champion` on `mrr_mean` (`--min-delta`) and holds promotion until `--apply` is confirmed explicitly.
- **Deployment & rollout suppression ([`rca_pipeline/drift_detector.py`](rca_pipeline/drift_detector.py), [`deploy/helm/`](deploy/helm)):** Helm chart for cluster rollouts and Chaos Mesh fault-injection manifests ([`k8s/chaos/`](k8s/chaos)). An Evidently drift job raises an alert and never retrains on its own ([`docs/OPERATIONS.md`](docs/OPERATIONS.md)). An ADWIN filter, used in the research benchmarks, drops the windows that follow a distribution shift.
- **Result provenance (`make verify-manifest`):** CI checks the SHA-256 of the result and demo files listed in [`results_transmission/canonical_results_manifest.json`](results_transmission/canonical_results_manifest.json).

## Measured results and limits

Evaluated on public [RCAEval](docs/rcaeval_data.md) microservice incidents (metrics only, seeds `7, 42, 123`, single CPU thread per ranker; full tables, timings and paired 10,000-draw bootstrap intervals in [`benchmarks/results.md`](benchmarks/results.md)):

The packaged model and this benchmark get no service call graph, only metrics. No information passes between services, so these scores say nothing about the value of the graph. Graph runs are in section 3 and in [`docs/paper_results.md`](docs/paper_results.md).

### 1. In-family 5-fold cross-validation (`RE1`, grouped by `(service, fault)`)

| System | STA `AC@1` | STA `Avg@5` | Best reference `AC@1` | Best reference `Avg@5` | Paired `AC@1` gain [95% CI] |
|---|---:|---:|---:|---:|---|
| `RE1` Online Boutique | **0.867 ± 0.036** | **0.925 ± 0.018** | 0.728 (BARO) | 0.894 (BARO) | **+0.139** [+0.080, +0.205], p=0.0001 |
| `RE1` Sock Shop | **0.939 ± 0.015** | **0.983 ± 0.005** | 0.856 (Nsigma) | 0.958 (Nsigma) | **+0.083** [+0.024, +0.144], p=0.006 |
| `RE1` Train Ticket | **0.819 ± 0.025** | **0.925 ± 0.017** | 0.592 (BARO) | 0.814 (BARO) | **+0.227** [+0.157, +0.299], p=0.0001 |

Speed on one CPU thread: the median STA ranking takes 15 to 94 ms per incident. The CIRCA and RCD baselines take 3 to 24 s on Online Boutique and Sock Shop, and much longer on Train Ticket, up to the 1800 s budget ([source](benchmarks/results.md)). 

The O(N+k²) cost against O(N²) is theoretical. The measured times below, on synthetic graphs, do not demonstrate it: STA and a full-graph GCN are about even on large graphs, and the GCN is faster on small ones ([`results/scaling_benchmark.json`](results/scaling_benchmark.json), `make scaling`).

| Services | STA, median ms | Full-graph GCN, median ms |
|---:|---:|---:|
| 14 | 1.52 | 0.85 |
| 500 | 3.11 | 5.33 |
| 1000 | 5.11 | 4.89 |
| 2000 | 9.04 | 9.55 |

### 2. Zero-shot transfer to unseen fault families (`RE2` resource/network, `RE3` code bugs)

Models fitted strictly on `RE1` are evaluated without re-tuning on `RE2` and `RE3`:

- **Where transfer holds:** STA significantly outperforms references on **`RE2` Online Boutique** (`0.896` vs `0.800` Nsigma, **+0.096**, `p=0.007`) and matches Nsigma/BARO within statistical noise on `RE2` Sock Shop (`0.874` vs `0.844`), `RE2` Train Ticket (`0.789` vs `0.789`), `RE3` Online Boutique (`0.944` vs `0.900`) and `RE3` Sock Shop (`0.789` vs `0.767`).
- **Known failure mode (`RE3` Train Ticket code faults):** on unseen Java code-level bugs in Train Ticket, zero-shot STA drops to `0.278 ± 0.275` `AC@1` while distribution-free statistical detectors (`BARO`, `Nsigma`) reach `0.867`. Keep statistical rankers alongside STA when code-level faults dominate ([`docs/model_card.md`](docs/model_card.md), [`docs/reference_audit.md`](docs/reference_audit.md)).

### 3. Private cluster (historical measurement)

Sock Shop (14 microservices) on the internal cluster, with faults injected by Chaos Mesh in 5 scenarios. 1520 metric windows, 80/20 split, 5 seeds ([`paper_benchmark_observit.json`](results_transmission/paper_benchmark_observit.json)). The raw telemetry is private, so this cannot be rerun from the repository.

| Model | `Avg@1` (mean ± std over seeds) | `Avg@5` |
|---|---:|---:|
| STA | 0.796 ± 0.043 | 0.942 ± 0.062 |
| GATv2 | 0.762 ± 0.034 | 0.988 ± 0.006 |

Read it as a tie between the two models at this size. Also:

- Windows overlap (one step apart) and are split at random, so train and test windows come from the same fault runs. The score is optimistic and says nothing about new incidents.
- These figures use the ADWIN filter, which drops windows that follow a distribution shift: on average 19.8% of training windows and 5.9% of test windows. Without it STA reaches 0.776.
- On the cascade scenario (network delay between `orders` and `orders-db`), STA collapses to 0.043 against 0.459 for GATv2.

On synthetic graphs, over 10 seeds ([`paper_benchmark_sim_10seed.json`](results_transmission/paper_benchmark_sim_10seed.json)):

- At 100 services, STA reaches an `Avg@1` of 0.528 ± 0.044 against 0.505 ± 0.045 for GATv2, a lead of 2.3 points.
- At 20 services, STA is behind: 0.819 ± 0.097 against 0.828 ± 0.037.
- At 100 services, the selector alone ties the full STA (0.529 ± 0.044 top-1 accuracy), so the second stage adds nothing there.

## Reproduce and documentation

Tests, lint and the demo need the development and data tools. Install them first, in the same environment:

```sh
make dev PYTHON=.venv/bin/python               # pytest, ruff, mypy, pyarrow, pre-commit hooks
make test PYTHON=.venv/bin/python              # unit tests (rca_pipeline + FastAPI serving)
make lint PYTHON=.venv/bin/python              # ruff + mypy
make verify-manifest PYTHON=.venv/bin/python   # SHA-256 provenance verification
make demo PYTHON=.venv/bin/python              # rank a public incident vs BARO (downloads it)
```

See the [tutorial](docs/tutorial.md), [architecture](docs/architecture.md), [operations runbook](docs/OPERATIONS.md), [reproducibility notes](docs/reproducibility.md) and [MIT License](LICENSE).
