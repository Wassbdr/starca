# Model card

**Use.** Suggest which service an on-call engineer should look at first, once an incident has started. Treat the ranking as a lead to check, not as a trigger for automated repair.

**What is packaged.** `rca_pipeline/re1.pt` holds five small STA models, trained with seeds 7, 42, 123, 1337 and 2025. Each one trained on the public RCAEval RE1 cases (375 incidents on Online Boutique, Sock Shop and Train Ticket), for the same number of epochs, on one CPU thread. Cases without a metric for the injected service cannot supervise training. The file holds weights and scaling constants, no telemetry. `make bundle` rebuilds it, and two rebuilds gave the same file.

**How a service is scored.** The scores of the five models are standardized and averaged. Then comes half of a score without training: the standardized logarithm of the farthest reading after the start, in standard deviations of the period before. The weight and the form of this score were chosen on RE1.

**Input.** Numeric service metrics on both sides of a known start, with consistent time units. The trained part reads CPU, memory, disk, socket, workload, latency and errors. The other part also reads any other metric. See the [tutorial](tutorial.md).

**Measured.** On 360 public incidents that were not used for training (RCAEval RE2 and RE3), with the true start and 300 seconds on each side, the right service comes first in 0.874 of cases, as a mean of six suites. Nsigma, a rule without training, reaches 0.828. The difference, +0.046, has a 95% interval of [-0.002, +0.096]: it is not established. On RE2 Train Ticket the model is behind Nsigma, 0.711 against 0.789. Redo it with `make compare`.

**What weakens these figures.**

- RE2 and RE3 were not untouched. The project had already compared two variants on them, and dropped one for its result on RE2. A bad result on RE3 Train Ticket is also what led to the present version.
- The file shipped before this one scored 0.894. It was a favourable draw that `make bundle` did not give back.
- A single seed is not reliable: alone, the five models score from 0.770 to 0.894. That is why five are averaged.
- With an estimated start instead of the true one, the first service is right in 49% of cases instead of 84% (counted over cases, not suites).
- RCAEval injects faults into demo applications. Nothing here was measured on real production incidents.

**Limits.** The packaged model gets no call graph, so no information passes between services. A service without metrics cannot be ranked. Traces and logs are not read. Scores order the services of one incident; they are not probabilities.

**Not to be confused with** the [per-system benchmark](../benchmarks/results.md), which trains separate models on RE1 for each system. Those scores are not the ones of this file.
