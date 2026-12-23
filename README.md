# starca

**Which service should I look at first? starca ranks the likely origin of an incident from a metrics export.**

When one microservice fails, the services around it fail too and alerts fire everywhere. starca is for the on-call engineer who has a CSV or a Prometheus server and a rough start time. It returns a short list of services, with the metric that moved in each.

Nothing to install in the cluster, no LLM, no API key: the data stays on your machine.

![starca ranks a public RCAEval incident](showcase/demo.gif)

```text
$ rca rank re2ob_checkoutservice_cpu_1 --top-k 3
Rank  Service  Score  Why
   1  checkoutservice  4.8201  cpu 0.429 -> peak 20 (+244 sd); socket 9 -> peak 11 (flat before)
   2  emailservice  0.0580  latency-90 0.0046 -> peak 0.00486 (+4.9 sd)
   3  currencyservice  -0.3032  cpu 18.8 -> peak 10.3 (-3.6 sd); socket 4 -> peak 6 (flat before)
nsigma agrees
```

*A public incident: a CPU fault injected into `checkoutservice` of Online Boutique. It is an easy one, and Nsigma finds it too.*

## How good is it

Scored on 360 public incidents of [RCAEval](docs/rcaeval_data.md) (RE2 and RE3, metrics only, true start time given), with the model you install. AC@1 is the share of incidents where the right service comes first.

| Mean of the six suites | AC@1 | Avg@5 |
|---|---:|---:|
| **starca** | **0.874** | **0.957** |
| Nsigma (rule, no training) | 0.828 | 0.929 |
| BARO (rule, no training) | 0.309 | 0.799 |

- **Ahead of Nsigma on average, but not proven at one try:** +0.046 AC@1, 95% interval [-0.002, +0.096]. **It loses on RE2 Train Ticket**, 0.711 against 0.789. Nsigma needs no training. `rca rank` tells you when Nsigma puts another service first.
- **The earlier checkpoint scored 0.894, and that was luck.** `make bundle` could not rebuild it (0.798), so one training run is not a reliable model: alone, the five models used now score from 0.770 to 0.894. Their average replaces it, and two rebuilds gave the same file. Five other seeds give 0.867.
- **RE2 and RE3 were not untouched.** This version was chosen on RE1 only and scored once. But the project had already compared earlier variants on RE2 and RE3, and a bad result on RE3 is what led to this version.
- **On a system it never saw in training:** 0.852.

`make compare` redoes this table and writes the rank of every incident to `benchmarks/product.md`.

## Install

Linux, Python 3.9 to 3.12 (`torch==2.2.2` has no wheel for later versions). No GPU needed.

```sh
pip install "starca[serve] @ git+https://github.com/Wassbdr/starca" --extra-index-url https://download.pytorch.org/whl/cpu
```

It downloads PyTorch and takes about 1.3 GB on disk.

## Use it on your data

**From a CSV.** One `time` column, then one column per service and metric, such as `checkout_cpu` or `cart-db_latency-90`. The first underscore separates the service from the metric, so write `shop-cart_cpu`, not `shop_cart_cpu`.

```sh
rca rank metrics.csv --start 2026-12-22T14:05:00Z
rca rank metrics.csv                      # the start is estimated, and printed
rca rank metrics.csv --method nsigma      # or baro: the statistical references
```

**From Prometheus.**

```sh
rca export --url http://localhost:9090 --namespace shop --start 2026-12-22T14:05:00Z
rca rank incident.csv --start 2026-12-22T14:05:00Z
```

**From Python or HTTP.**

```python
from rca_pipeline import rank

for candidate in rank("metrics.csv", inject_time=1700000002):
    print(candidate.rank, candidate.service, candidate.reasons)
```

```sh
uvicorn serving.serve:app --port 8080     # POST /predict, /ready, /metrics
```

The [tutorial](docs/tutorial.md) has the formats, the options and a full example.

## When to use something else

- **You can install agents in the cluster:** [Coroot](https://github.com/coroot/coroot) collects the data itself and shows the service map.
- **An LLM may read your systems:** [HolmesGPT](https://github.com/HolmesGPT/holmesgpt) investigates logs, events and metrics, and answers in text.
- **You want a method without training, or to compare many:** [BARO](https://github.com/phamquiluan/baro) and [RCAEval](https://github.com/phamquiluan/RCAEval), both on PyPI.
- **The fault only shows in logs or traces:** starca reads metrics only.

## Limits

- **The start time matters.** Without `--start`, starca estimates it and is often wrong: within 60 seconds in 49% of the 360 incidents. The right service then comes first in 49% of them, instead of 84% with the true start.
- **No call graph is used.** From a CSV, services are scored on their own metrics. The graph network of the research project gets no edges here, so these scores say nothing about the value of a graph.
- **Scores are not probabilities.** They order the services of one incident.
- **A service without metrics cannot be ranked.**
- **Public benchmarks only.** RCAEval injects faults in demo applications. There is no measurement on real production incidents.
- **Not tested here:** Docker images and the Helm chart, for lack of Docker on the test machine.

## The research behind it

starca was built during an AIOps research internship at Devoteam (Devoteam Research, Cloud Autonome axis), where it is used internally with the early-warning companion [`ewat`](https://github.com/Wassbdr/ewat), as a shadow deployment on an internal Kubernetes cluster. There are no external users.

[Research results](docs/research.md) has the per-system benchmark, the synthetic graphs, the private cluster and what each of them does not prove. The cluster score of 0.796 is optimistic: its training and test windows come from the same fault runs. The [MLOps side](docs/OPERATIONS.md) covers MLflow, manual promotion, drift detection and Helm.

## Develop

```sh
git clone https://github.com/Wassbdr/starca && cd starca
python3 -m venv .venv && make dev PYTHON=.venv/bin/python
make test lint verify-manifest PYTHON=.venv/bin/python
make compare PYTHON=.venv/bin/python      # redo the table above
```

[Model card](docs/model_card.md), [reproducibility notes](docs/reproducibility.md), [changelog](CHANGELOG.md), [MIT License](LICENSE).
