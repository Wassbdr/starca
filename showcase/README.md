# Rebuild the demo

`make demo` ranks one public incident with starca, then with the Nsigma and BARO rules. Nothing is replayed: all three run on your machine. The case is an RCAEval RE2 fault on Online Boutique. `rca data --demo` fetches its metrics and start time from the [pinned public mirror](../docs/rcaeval_data.md) and checks them.

`make showcase` records the same commands as a GIF and an MP4, and redraws the poster and `showcase.json`. It needs FFmpeg, [VHS](https://github.com/charmbracelet/vhs) and [ttyd](https://github.com/tsl0922/ttyd). The scores on the poster come from `benchmarks/product.json`, written by `make compare`.

One easy case shows the output, not the accuracy. For that, see [benchmarks/product.md](../benchmarks/product.md).
