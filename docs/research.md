# Research results

These results come from the research project behind starca. They are not the score of the model you install: that one is in the [README](../README.md#how-good-is-it).

The first two sections use separate models, fitted per system on RE1. The last ones use synthetic graphs and a private cluster.

Evaluated on public [RCAEval](rcaeval_data.md) microservice incidents (metrics only, seeds `7, 42, 123`, single CPU thread per ranker; full tables, timings and paired 10,000-draw bootstrap intervals in [`benchmarks/results.md`](../benchmarks/results.md)):

The packaged model and this benchmark get no service call graph, only metrics. No information passes between services, so these scores say nothing about the value of the graph. Graph runs are in section 3 and in [`docs/paper_results.md`](paper_results.md).

### 1. In-family 5-fold cross-validation (`RE1`, grouped by `(service, fault)`)

| System | STA `AC@1` | STA `Avg@5` | Best reference `AC@1` | Best reference `Avg@5` | Paired `AC@1` gain [95% CI] |
|---|---:|---:|---:|---:|---|
| `RE1` Online Boutique | **0.867 ± 0.036** | **0.925 ± 0.018** | 0.728 (BARO) | 0.894 (BARO) | **+0.139** [+0.080, +0.205], p=0.0001 |
| `RE1` Sock Shop | **0.939 ± 0.015** | **0.983 ± 0.005** | 0.856 (Nsigma) | 0.958 (Nsigma) | **+0.083** [+0.024, +0.144], p=0.006 |
| `RE1` Train Ticket | **0.819 ± 0.025** | **0.925 ± 0.017** | 0.592 (BARO) | 0.814 (BARO) | **+0.227** [+0.157, +0.299], p=0.0001 |

Speed on one CPU thread: the median STA ranking takes 15 to 94 ms per incident. The CIRCA and RCD baselines take 3 to 24 s on Online Boutique and Sock Shop, and much longer on Train Ticket, up to the 1800 s budget ([source](../benchmarks/results.md)). 

The O(N+k²) cost against O(N²) is theoretical. The measured times below, on synthetic graphs, do not demonstrate it: STA and a full-graph GCN are about even on large graphs, and the GCN is faster on small ones ([`results/scaling_benchmark.json`](../results/scaling_benchmark.json), `make scaling`).

| Services | STA, median ms | Full-graph GCN, median ms |
|---:|---:|---:|
| 14 | 1.52 | 0.85 |
| 500 | 3.11 | 5.33 |
| 1000 | 5.11 | 4.89 |
| 2000 | 9.04 | 9.55 |

### 2. Zero-shot transfer to unseen fault families (`RE2` resource/network, `RE3` code bugs)

Models fitted strictly on `RE1` are evaluated without re-tuning on `RE2` and `RE3`:

- **Where transfer holds:** STA significantly outperforms references on **`RE2` Online Boutique** (`0.896` vs `0.800` Nsigma, **+0.096**, `p=0.007`) and matches Nsigma/BARO within statistical noise on `RE2` Sock Shop (`0.874` vs `0.844`), `RE2` Train Ticket (`0.789` vs `0.789`), `RE3` Online Boutique (`0.944` vs `0.900`) and `RE3` Sock Shop (`0.789` vs `0.767`).
- **Known failure mode (`RE3` Train Ticket code faults):** on unseen Java code-level bugs in Train Ticket, zero-shot STA drops to `0.278 ± 0.275` `AC@1` while distribution-free statistical detectors (`BARO`, `Nsigma`) reach `0.867`. Keep statistical rankers alongside STA when code-level faults dominate ([`docs/model_card.md`](model_card.md), [`docs/reference_audit.md`](reference_audit.md)).

### 3. Private cluster (historical measurement)

Sock Shop (14 microservices) on the internal cluster, with faults injected by Chaos Mesh in 5 scenarios. 1520 metric windows, 80/20 split, 5 seeds ([`paper_benchmark_observit.json`](../results_transmission/paper_benchmark_observit.json)). The raw telemetry is private, so this cannot be rerun from the repository.

| Model | `Avg@1` (mean ± std over seeds) | `Avg@5` |
|---|---:|---:|
| STA | 0.796 ± 0.043 | 0.942 ± 0.062 |
| GATv2 | 0.762 ± 0.034 | 0.988 ± 0.006 |

Read it as a tie between the two models at this size. Also:

- Windows overlap (one step apart) and are split at random, so train and test windows come from the same fault runs. The score is optimistic and says nothing about new incidents.
- These figures use the ADWIN filter, which drops windows that follow a distribution shift: on average 19.8% of training windows and 5.9% of test windows. Without it STA reaches 0.776.
- On the cascade scenario (network delay between `orders` and `orders-db`), STA collapses to 0.043 against 0.459 for GATv2.

On synthetic graphs, over 10 seeds ([`paper_benchmark_sim_10seed.json`](../results_transmission/paper_benchmark_sim_10seed.json)):

- At 100 services, STA reaches an `Avg@1` of 0.528 ± 0.044 against 0.505 ± 0.045 for GATv2, a lead of 2.3 points.
- At 20 services, STA is behind: 0.819 ± 0.097 against 0.828 ± 0.037.
- At 100 services, the selector alone ties the full STA (0.529 ± 0.044 top-1 accuracy), so the second stage adds nothing there.

### What it would take to redo the cluster figure

The split by window is the weak point of the 0.796. The code to measure it properly is ready, the data are not here:

1. **Files.** The `dataset_<run_id>.csv` exports written by `rca_pipeline/dataset_builder.py` on that cluster, with the columns `timestamp`, `pod`, `cpu_usage`, `ram_usage`, `network_tx`, `network_rx`, `error_rate`, `label` and `root_cause`. They are private and are not in this repository.
2. **Group.** One fault run is a stretch of samples without a gap of more than 15 seconds. `GraphBuilder.create_sliding_windows` writes it on every window as `run`.
3. **Split.** `split_by_run` sends whole runs to one side, by root cause. A root cause with a single run cannot be tested.
4. **Command.** `python -m rca_pipeline.benchmark_real --observit-csv <folder> --observit-topology sock_shop --split run --seeds 42,123,7,1337,2025 --epochs 100 --sta-contrastive-warmup 0 --enable-drift --output-json out.json`, then the same line with `--split window` for the old figure.

The result will probably be lower than 0.796. The command has only been tried on a made-up file, to check that it runs.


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

- **Inference API & observability ([`serving/serve.py`](../serving/serve.py)):** FastAPI service exposing `POST /predict`, Kubernetes `/health` and `/ready` probes, structured `x-request-id` JSON logs, and Prometheus metrics (`rca_predictions_total`, `rca_predict_latency_seconds`, `rca_model_info`), paired with [`deploy/grafana/rca-model-slo.json`](../deploy/grafana/rca-model-slo.json) and [`deploy/prometheus/prometheus.yml`](../deploy/prometheus/prometheus.yml).
- **Registry & human promotion gate ([`rca_pipeline/promote.py`](../rca_pipeline/promote.py), [`deploy/mlflow/mlflow.yaml`](../deploy/mlflow/mlflow.yaml)):** compares `@challenger` against `@champion` on `mrr_mean` (`--min-delta`) and holds promotion until `--apply` is confirmed explicitly.
- **Deployment & rollout suppression ([`rca_pipeline/drift_detector.py`](../rca_pipeline/drift_detector.py), [`deploy/helm/`](../deploy/helm)):** Helm chart for cluster rollouts and Chaos Mesh fault-injection manifests ([`k8s/chaos/`](../k8s/chaos)). An Evidently drift job raises an alert and never retrains on its own ([`docs/OPERATIONS.md`](OPERATIONS.md)). An ADWIN filter, used in the research benchmarks, drops the windows that follow a distribution shift.
- **Result provenance (`make verify-manifest`):** CI checks the SHA-256 of the result and demo files listed in [`results_transmission/canonical_results_manifest.json`](../results_transmission/canonical_results_manifest.json).
