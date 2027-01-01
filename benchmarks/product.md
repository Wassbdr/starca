# The shipped model on public incidents

Written by `benchmarks/compare.py` (`make compare`); do not edit by hand. The tools
are the packaged model, through `rca_pipeline`, and the `nsigma` and `robust_scorer`
rules of `fse-baro` 0.2.2. All receive the same metrics and the true start. RE1 is
left out: the model is trained on it.

## 600 s on each side

Each cell is AC@1 / AC@3 / Avg@5.

| Suite | Cases | starca | Nsigma | BARO |
|---|---:|---:|---:|---:|
| re2ob | 90 | 0.856 / 0.989 / 0.958 | 0.789 / 0.944 / 0.911 | 0.144 / 0.878 / 0.742 |
| re2ss | 90 | 0.878 / 0.989 / 0.962 | 0.856 / 0.956 / 0.944 | 0.067 / 0.956 / 0.764 |
| re2tt | 90 | 0.711 / 0.933 / 0.880 | 0.756 / 0.833 / 0.831 | 0.667 / 0.822 / 0.800 |
| re3ob | 30 | 0.967 / 0.967 / 0.973 | 0.833 / 0.933 / 0.893 | 0.000 / 0.967 / 0.767 |
| re3ss | 30 | 0.900 / 1.000 / 0.980 | 0.567 / 0.900 / 0.833 | 0.000 / 0.967 / 0.740 |
| re3tt | 30 | 0.933 / 1.000 / 0.987 | 0.800 / 1.000 / 0.960 | 0.767 / 1.000 / 0.953 |
| **Mean of the suites** | 360 | **0.874 / 0.980 / 0.957** | 0.767 / 0.928 / 0.896 | 0.274 / 0.931 / 0.794 |

starca minus each rule in AC@1, with a 95% bootstrap interval:

| Suite | starca - Nsigma | starca - BARO |
|---|---:|---:|
| re2ob | +0.067 [+0.000, +0.144] | +0.711 [+0.600, +0.811] |
| re2ss | +0.022 [-0.044, +0.089] | +0.811 [+0.722, +0.889] |
| re2tt | -0.044 [-0.156, +0.067] | +0.044 [-0.089, +0.178] |
| re3ob | +0.133 [+0.033, +0.267] | +0.967 [+0.900, +1.000] |
| re3ss | +0.333 [+0.100, +0.567] | +0.900 [+0.767, +1.000] |
| re3tt | +0.133 [+0.000, +0.300] | +0.167 [+0.000, +0.333] |
| mean | +0.107 [+0.052, +0.165] | +0.600 [+0.554, +0.646] |

Suites where starca has the lower AC@1: re2tt against Nsigma (0.711 against 0.756).

## 300 s on each side

Each cell is AC@1 / AC@3 / Avg@5.

| Suite | Cases | starca | Nsigma | BARO |
|---|---:|---:|---:|---:|
| re2ob | 90 | 0.856 / 0.989 / 0.958 | 0.800 / 0.933 / 0.911 | 0.133 / 0.878 / 0.731 |
| re2ss | 90 | 0.878 / 0.989 / 0.962 | 0.844 / 0.978 / 0.951 | 0.133 / 0.956 / 0.780 |
| re2tt | 90 | 0.711 / 0.933 / 0.880 | 0.789 / 0.856 / 0.842 | 0.722 / 0.844 / 0.820 |
| re3ob | 30 | 0.967 / 0.967 / 0.973 | 0.900 / 0.967 / 0.940 | 0.000 / 0.967 / 0.773 |
| re3ss | 30 | 0.900 / 1.000 / 0.980 | 0.767 / 1.000 / 0.953 | 0.000 / 1.000 / 0.733 |
| re3tt | 30 | 0.933 / 1.000 / 0.987 | 0.867 / 1.000 / 0.973 | 0.867 / 0.967 / 0.953 |
| **Mean of the suites** | 360 | **0.874 / 0.980 / 0.957** | 0.828 / 0.956 / 0.929 | 0.309 / 0.935 / 0.799 |

starca minus each rule in AC@1, with a 95% bootstrap interval:

| Suite | starca - Nsigma | starca - BARO |
|---|---:|---:|
| re2ob | +0.056 [-0.011, +0.122] | +0.722 [+0.611, +0.822] |
| re2ss | +0.033 [-0.033, +0.100] | +0.744 [+0.656, +0.833] |
| re2tt | -0.078 [-0.189, +0.033] | -0.011 [-0.133, +0.111] |
| re3ob | +0.067 [+0.000, +0.167] | +0.967 [+0.900, +1.000] |
| re3ss | +0.133 [-0.067, +0.333] | +0.900 [+0.767, +1.000] |
| re3tt | +0.067 [-0.067, +0.200] | +0.067 [-0.067, +0.200] |
| mean | +0.046 [-0.002, +0.096] | +0.565 [+0.522, +0.607] |

Suites where starca has the lower AC@1: re2tt against Nsigma (0.711 against 0.789); re2tt against BARO (0.711 against 0.722).

## Other model files, 300 s on each side

Each cell is AC@1 / Avg@5. Every row but the rules and the previous file uses the same
statistical score as the shipped model, unless it says otherwise.

| Model | re2ob | re2ss | re2tt | re3ob | re3ss | re3tt | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nsigma | 0.800 / 0.911 | 0.844 / 0.951 | 0.789 / 0.842 | 0.900 / 0.940 | 0.767 / 0.953 | 0.867 / 0.973 | 0.828 / 0.929 |
| shipped file | 0.856 / 0.958 | 0.878 / 0.962 | 0.711 / 0.880 | 0.967 / 0.973 | 0.900 / 0.980 | 0.933 / 0.987 | 0.874 / 0.957 |
| shipped file: ensemble, no statistical score | 0.833 / 0.956 | 0.878 / 0.964 | 0.811 / 0.898 | 0.833 / 0.920 | 0.733 / 0.947 | 0.733 / 0.880 | 0.804 / 0.927 |
| shipped file: seed 7 alone | 0.867 / 0.962 | 0.911 / 0.969 | 0.700 / 0.836 | 0.933 / 0.967 | 0.767 / 0.947 | 0.833 / 0.947 | 0.835 / 0.938 |
| shipped file: seed 42 alone | 0.900 / 0.969 | 0.878 / 0.964 | 0.722 / 0.889 | 0.967 / 0.993 | 0.933 / 0.987 | 0.967 / 0.993 | 0.894 / 0.966 |
| shipped file: seed 123 alone | 0.811 / 0.942 | 0.867 / 0.962 | 0.644 / 0.847 | 0.867 / 0.933 | 0.633 / 0.880 | 0.800 / 0.953 | 0.770 / 0.920 |
| shipped file: seed 1337 alone | 0.822 / 0.913 | 0.889 / 0.956 | 0.622 / 0.840 | 0.933 / 0.953 | 0.933 / 0.987 | 0.667 / 0.873 | 0.811 / 0.920 |
| shipped file: seed 2025 alone | 0.778 / 0.933 | 0.856 / 0.953 | 0.678 / 0.816 | 0.900 / 0.940 | 0.633 / 0.900 | 0.867 / 0.960 | 0.785 / 0.917 |

## History of the shipped file

- The file shipped before this one scored higher on these cases than a new training run of
  the same code tends to. It was a favourable draw: `make bundle` did not give it back. It
  was replaced by the mean of five seeds plus a statistical score, which `make bundle`
  rebuilds. Its scores are in the table above as "previous file".
- A single seed is not a reliable model: see the rows of the seeds alone.
- The form and the weight of the statistical score were chosen on RE1 only.
- RE2 and RE3 were not untouched: the project had already compared two STA variants on
  them, and one of them (`ratio`) was dropped for doing worse on RE2.

To rebuild a row, train the model file and score it:

```sh
python -m rca_pipeline.train_re1 --data-root CASES --seeds 1 2 3 4 5 --output m.pt
python benchmarks/compare.py --data CASES --bundle m.pt --label "seeds 1 to 5"
# the system under test left out of training: ob here, then ss and tt
python -m rca_pipeline.train_re1 --data-root CASES --exclude-system ob --output m.pt
python benchmarks/compare.py --data CASES --bundle m.pt \
    --label "tested system left out" --cases 're[23]ob_*'
```
