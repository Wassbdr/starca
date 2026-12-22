# Contributing

New to the project? Start with the [`README.md`](README.md) to install it, then
the [documentation index](docs/README.md) for the code map and the result files.

## Running the test suite

```bash
python3 -m venv .venv                   # Python 3.9 to 3.12
make dev PYTHON=.venv/bin/python        # CPU torch, .[dev,serve,data] with the pinned constraints, hooks
make test PYTHON=.venv/bin/python
```

`make test` runs both `rca_pipeline/tests` and `serving/tests`.
`make coverage PYTHON=.venv/bin/python` adds the coverage gate.

## Linting

```bash
make lint PYTHON=.venv/bin/python       # ruff check + mypy
make format PYTHON=.venv/bin/python     # ruff format + ruff check --fix
```

The project follows `ruff` with `line-length = 100`, `target-version = py39`,
and rules `E, F, I, UP, B`. Fix errors before opening a PR. `pre-commit install`
(via `make dev`) wires the same checks into your commits.

## Code conventions

- Python 3.9 to 3.12. Torch + `torch_geometric` for the GNN layers.
- **No dependency that is not declared in `pyproject.toml`** - it is the single
  source of truth, there is no `requirements.txt` to keep in sync.
- Default seeds: `42, 123, 7, 1337, 2025`. Default simulated sizes: `20, 50, 100`.
  Changing either invalidates comparison with the reported tables.
- Every entry point accepts `--config <yaml>` validated by pydantic
  (`rca_pipeline/config.py`); unknown keys fail loudly. Versioned configs live in
  [`configs/`](configs/).

## Guardrails

These are not style preferences - breaking one of them silently invalidates a
reported result.

- **`--sta-contrastive-warmup 0` on every real-world benchmark.** With
  `warmup = 10`, TrainTicket Avg@1 collapses from 73.3 % to 0.0 % (3 seeds,
  20 cases). Evidence: `results_transmission/warmup_real_trainticket_w{0,10}.json`.
  The guardrail is enforced at config-load time - do not weaken it.
- **Never modify `results_transmission/canonical_results_manifest.json*`.** It is
  the frozen defense artifact; its SHA-256 is what makes the reported numbers
  verifiable. Regenerating results means writing a *new* file, not editing this one.
- **Never commit `*.pt`, `checkpoints/`, `datasets/`, `rcaeval/data/`, or
  generated `benchmark*.json`.** They are in `.gitignore` for a reason (`rcaeval/`
  alone is ~39 GB).
- **Do not mock the loaders or the DB in integration tests.** An integration test
  that mocks its data source tests nothing.
- Cite `paper_benchmark_*.json` only. The `rca_pipeline/*_prepublish.json` files
  are short-epoch legacy artifacts whose `reference_top1` fields are stale.

## Commit convention

Use the [Conventional Commits](https://www.conventionalcommits.org/) format:

```
feat: add trace feature extractor for Jaeger spans
fix: handle missing edge_index in GraphBuilder
docs: update COMPARABILITY_MATRIX with MM strict results
```

## Reporting bugs

Open an issue on GitHub. Include:
1. The exact command you ran.
2. The full stack trace.
3. Python version (`python --version`) and PyTorch version (`python -c "import torch; print(torch.__version__)"`).

## Branch policy

- `main` is the stable branch; all results in `results_transmission/` are tied to it.
- Open a PR for any change; CI must be green before merge.
