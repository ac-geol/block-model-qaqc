"""Imperial projects: feet, short tons per cubic foot, short tons and troy ounces per short ton."""

from __future__ import annotations

import io as stdio

import numpy as np
import pandas as pd
import pytest
from synthetic import make_model, to_imperial

from qaqc import config, pipeline, report
from qaqc.context import prepare
from qaqc.demo import make_demo_project


@pytest.fixture
def imperial(run_checks):
    """A clean model rewritten as imperial: density in short tons/ft3, gold in oz/ton.

    The coordinates and block sizes are read as feet (the numbers stay the same).
    """
    m, elements = to_imperial(make_model("regular", inject=False))
    frame = pd.read_csv(stdio.StringIO(m.csv), dtype=str, keep_default_na=False)
    settings = {"units": "imperial", "elements": elements}
    ctx = run_checks(
        m, modules=("geometry", "density", "grades", "classification"), settings=settings
    )
    return ctx, frame


def test_tonnage_is_volume_times_density(imperial):
    ctx, frame = imperial
    bm = ctx.bm
    use = ctx.analysis_mask
    expected = np.nansum(bm["_VOL"].to_numpy()[use] * bm["sg"].to_numpy(dtype=np.float64)[use])
    assert ctx.bundle["geometry"]["total_tonnes"] == pytest.approx(expected, rel=1e-9)
    assert ctx.bundle["units"]["tonnage"] == "short tons"
    assert ctx.bundle["units"]["volume"] == "ft³"


def test_default_imperial_density_range_flags_nothing(imperial):
    ctx, _ = imperial
    assert ctx.cfg.density_range == (0.045, 0.175)
    assert ctx.flags.counts()["FLAG_SG_ANOMALY"] == 0


def test_gold_ounces_are_short_tons_times_oz_per_ton(imperial):
    ctx, _ = imperial
    au = ctx.schema.elements["au"]
    assert au.unit == "opt" and au.metal_unit == "oz"
    assert ctx.schema.elements["cu"].metal_unit == "short tons"
    bm = ctx.bm
    use = ctx.analysis_mask & np.isfinite(bm["au"].to_numpy(dtype=np.float64))
    tons = bm["_TONNES"].to_numpy()[use]
    opt = bm["au"].to_numpy(dtype=np.float64)[use]
    rows = ctx.bundle["grades"]["elements"]["au"]["by_domain"]
    total = sum(r["contained_metal"] or 0.0 for r in rows)
    assert total == pytest.approx(np.nansum(tons * opt), rel=1e-6)


def test_same_flags_as_the_metric_model(imperial, run_checks):
    ctx, _ = imperial
    metric = run_checks(
        make_model("regular", inject=False),
        modules=("geometry", "density", "grades", "classification"),
    )
    assert ctx.flags.counts() == metric.flags.counts()


def test_report_uses_imperial_labels(imperial):
    ctx, _ = imperial
    pipeline.run_checks(ctx, ["support"])
    text = report.write_report(ctx).read_text(encoding="utf-8")
    for label in ("Short tons", "ft³", "short tons/ft³", "oz/ton"):
        assert label in text, label


# --- worked by hand -----------------------------------------------------------------------------


def _small(tmp_path, sg: str, gold: str, gold_col: str = "AU_OPT", **settings):
    """Two 50 x 50 x 20 ft blocks (50,000 ft3 each) with the same density and grades."""
    lines = [f"X,Y,Z,DX,DY,DZ,DOMAIN,DENSITY,NI_PCT,{gold_col},CLASS"]
    lines += [f"{x},25,10,50,50,20,ORE,{sg},2.0,{gold},MEAS" for x in (25, 75)]
    (tmp_path / "bm.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    data = {
        "project_name": "t",
        "units": "imperial",
        "paths": {"block_model_csv": "bm.csv", "output_dir": "out"},
        "elements": {"ni": {"unit": "pct"}, "au": {}},
    } | settings
    if data["units"] is None:
        del data["units"]
    ctx = prepare(config.from_dict(data, base_dir=tmp_path), use_cache=False)
    return pipeline.run_checks(ctx)


def _metal(ctx, el: str) -> float:
    return ctx.bundle["grades"]["elements"][el]["by_domain"][0]["contained_metal"]


def _messages(ctx, *severities: str) -> str:
    return " | ".join(w.message for w in ctx.warnings if w.severity in severities)


def test_tonnage_and_metal_by_hand(tmp_path):
    ctx = _small(tmp_path, sg="0.085", gold="0.25")
    # 2 x 50,000 ft3 x 0.085 short tons/ft3 = 8,500 short tons
    assert ctx.bundle["geometry"]["total_tonnes"] == pytest.approx(8_500, rel=1e-6)
    assert _metal(ctx, "au") == pytest.approx(8_500 * 0.25, rel=1e-6)  # 2,125 troy oz
    assert _metal(ctx, "ni") == pytest.approx(170, rel=1e-6)  # 2% = 170 short tons of nickel
    row = ctx.bundle["classification"]["inventory"][0]
    assert row["tonnes"] == pytest.approx(8_500, rel=1e-6)
    assert "ensity" not in _messages(ctx, "error", "warning")


def test_gold_in_grams_per_tonne_in_an_imperial_model(tmp_path):
    # 0.25 oz/ton = 0.25 x 31.1034768 g / 0.90718474 t = 8.5714 g/t: the ounces must not change
    ctx = _small(tmp_path, sg="0.085", gold="8.571434", gold_col="AU_GPT")
    assert _metal(ctx, "au") == pytest.approx(2_125, rel=1e-6)


# --- units that do not match --------------------------------------------------------------------


def test_metric_density_in_an_imperial_project_is_an_error(tmp_path):
    ctx = _small(tmp_path, sg="2.7", gold="0.25")
    assert "looks like t/m³, not short tons/ft³" in _messages(ctx, "error")


def test_tonnage_factor_is_recognised(tmp_path):
    ctx = _small(tmp_path, sg="11.8", gold="0.25")  # ft3 per short ton
    assert "tonnage factor" in _messages(ctx, "error")


def test_imperial_density_in_a_metric_project_is_an_error(tmp_path):
    ctx = _small(tmp_path, sg="0.085", gold="0.25", units="metric")
    assert "looks like short tons/ft³, not t/m³" in _messages(ctx, "error")


def test_metric_limits_left_in_an_imperial_settings_file(tmp_path):
    metric_leftovers = {
        "density": {"range": [1.5, 5.5]},
        "elements": {"ni": {"unit": "pct"}, "au": {"unit": "gpt"}},
    }
    ctx = _small(tmp_path, "0.085", "0.25", "AU", **metric_leftovers)
    text = _messages(ctx, "warning")
    assert "check that density: range" in text
    assert "set unit: opt" in text


def test_units_not_given(tmp_path):
    ctx = _small(tmp_path, sg="2.7", gold="0.25", units=None)
    assert ctx.cfg.units == "metric"
    assert "units is not set" in _messages(ctx, "warning")


def test_planted_problems_are_the_same_in_the_imperial_demo(tmp_path):
    counts = {}
    for system in ("metric", "imperial"):
        ctx, files = pipeline.run_project(make_demo_project(tmp_path / system, units=system))
        counts[system] = ctx.flags.counts()
        assert ctx.cfg.units == system
        text = files[report.REPORT_NAME].read_text(encoding="utf-8")
        assert f"Units: {system} (" in text
        assert ("Total short tons" in text) == (system == "imperial")
    assert counts["metric"] == counts["imperial"]
