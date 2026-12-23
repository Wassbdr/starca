# HTTP service

The service ranks an incident sent as metric series. By default it uses the model packaged with starca: nothing to train, no volume to mount.

```sh
pip install ".[serve]"                       # from the checkout
uvicorn serving.serve:app --port 8080
curl -X POST localhost:8080/predict -H 'content-type: application/json' -d @examples/incident_request.json
python scripts/demo_predict.py               # a simulated Sock Shop incident
```

On that simulated incident the packaged model puts the true cause, `carts`, fifth. The research bundle below, trained on data of the same kind, puts it first.

`docker compose up --build` starts the same service with Prometheus.

| Route | Use |
|---|---|
| `POST /predict` | Rank the services. `inject_time` is required here: the service does not estimate it. |
| `GET /info` | Model version, fingerprint, and the request format it expects |
| `GET /health`, `GET /ready` | Kubernetes probes; `/ready` runs a small ranking |
| `GET /metrics` | `rca_predictions_total{status}`, `rca_predict_latency_seconds`, `rca_model_info` |

There is no authentication. Do not expose the port beyond a trusted network.

| File | Purpose |
|---|---|
| `serve.py` | The FastAPI service |
| `Dockerfile`, `requirements.txt` | Its image |
| `rca_watcher.py`, `Dockerfile.watcher`, `k8s-watcher.yaml` | The research watcher, see below |
| `k8s-deployment.yaml` | Deployment and Service of the research bundle |
| `fetch_bundle.py` | Downloads a bundle from the MLflow registry |

## Research bundle (Sock Shop)

Set `MODEL_BUNDLE` to a bundle directory to serve a model trained on one cluster. `/predict` then takes a tensor instead of metric series:

```json
{"window": [[[...]]], "top_k": 3}
```

`window` has the shape `[services, metrics, steps]`, with raw values: the service normalizes them. `examples/sockshop_demo/bundle` is a small bundle to try.

**The watcher only works with such a bundle.** It polls Prometheus for the Sock Shop services, sends tensors, and shows `sta_sockshop_v1` as the model name. It does not work with the packaged model.

### Train, package, deploy one

```bash
# 1) Optuna HPO on sock-shop windows (~30-60 min on CPU)
python -m rca_pipeline.hpo_sta \
    --dataset-dir datasets/sockshop_runs \
    --topology sock_shop \
    --n-trials 25 \
    --output-json results_transmission/hpo_sta_sockshop.json

# 2) Train final model with best params, persist as bundle (~10 min)
python -m rca_pipeline.train_and_persist \
    --dataset-dir datasets/sockshop_runs \
    --topology sock_shop \
    --hpo-json results_transmission/hpo_sta_sockshop.json \
    --seeds 42,123,7,1337,2025 \
    --output-bundle checkpoints/sta_sockshop_v1 \
    --no-warmup

# 3) Smoke-test the bundle locally
python -m rca_pipeline.model_bundle checkpoints/sta_sockshop_v1

# 4) Build container
docker build -t rca-sta-serve:v1 -f serving/Dockerfile .

# 5) Local smoke test
docker run --rm -p 8080:8080 rca-sta-serve:v1 &
curl http://localhost:8080/health
curl http://localhost:8080/info | jq .config

# 6) Push + deploy (registry placeholder)
docker tag rca-sta-serve:v1 <REGISTRY>/rca-sta-serve:v1
docker push <REGISTRY>/rca-sta-serve:v1
sed -i "s|image: rca-sta-serve:v1|image: <REGISTRY>/rca-sta-serve:v1|" serving/k8s-deployment.yaml
kubectl apply -f serving/k8s-deployment.yaml
kubectl rollout status deployment/rca-sta-serve -n rca-sandbox

# 7) Verify
kubectl port-forward -n rca-sandbox svc/rca-sta-serve 8080:8080 &
curl http://localhost:8080/info
```
