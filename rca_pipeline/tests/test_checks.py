import sys

import numpy as np
import pandas as pd
import pytest

from rca_pipeline import RankingWarning, rank
from rca_pipeline.checks import export_warnings, quiet_threshold
from rca_pipeline.cli import main


def export(rows=200, jump=20.0, columns=("cart_cpu", "cart_mem", "order_cpu")):
    noise = np.random.default_rng(0).normal(0, 1, (rows, len(columns)))
    values = np.clip(noise, -2.5, 2.5)  # no stray reading to pass for a move
    values[rows // 2 :, 0] += jump
    frame = pd.DataFrame(values, columns=list(columns))
    frame.insert(0, "time", range(rows))
    return frame


def test_a_clear_incident_raises_no_warning():
    assert export_warnings(export(), 100, 600) == []


def test_service_cut_at_the_first_underscore():
    frame = export(columns=("shop_cart_cpu", "shop_redis_cpu", "order_cpu"))
    (message,) = export_warnings(frame, 100, 600)
    assert "filed under the service 'shop'" in message
    assert "shop-cart_cpu" in message
    for columns in (
        ("cart_container_cpu", "cart_container_mem", "order_cpu"),
        ("cart_container_cpu", "cart_disk_io", "order_cpu"),
    ):
        assert export_warnings(export(columns=columns), 100, 600) == []


def test_quiet_export():
    assert quiet_threshold(100_000) == pytest.approx(4.94, abs=0.01)
    (message,) = export_warnings(export(jump=0), 100, 600)
    assert "nothing moves clearly" in message
    flat = export(jump=0).assign(cart_error=[0] * 150 + [1] * 50)
    assert export_warnings(flat, 100, 600) == []


def test_missing_service_and_short_sides():
    frame = export().assign(order_cpu=np.nan)
    assert any("every value of service 'order'" in m for m in export_warnings(frame, 100, 600))
    assert any("only 4 samples before" in m for m in export_warnings(export(), 4, 600))
    assert any("only 3 samples from" in m for m in export_warnings(export(), 197, 600))


@pytest.mark.parametrize("start", [100, None])
def test_text_column_is_named(start):
    frame = export().assign(order_cpu="n/a-host")
    with pytest.raises(ValueError, match="Column 'order_cpu' holds text, such as 'n/a-host'"):
        rank(frame, inject_time=start)


def test_cli_warns_on_stderr_and_exits_zero(tmp_path, capsys, monkeypatch):
    path = tmp_path / "export.csv"
    export(jump=0).to_csv(path, index=False)
    monkeypatch.setattr(sys, "argv", ["rca", "rank", str(path), "--start", "100", "--json"])
    main()
    captured = capsys.readouterr()
    assert captured.out.startswith("[")
    assert "rca rank: Warning: nothing moves clearly" in captured.err
    with pytest.warns(RankingWarning, match="nothing moves"):
        rank(path, inject_time=100)
