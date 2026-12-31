"""Whole run: pipeline order and the `python -m qaqc run` command."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml
from synthetic import make_model

from qaqc import config, pipeline
from qaqc.__main__ import main
from qaqc.context import prepare
from qaqc.demo import make_demo_project


@pytest.fixture
def project(tmp_path):
    return make_demo_project(tmp_path / "demo", kind="sub_blocked", style="datamine")


def test_run_project_writes_outputs(project):
    ctx, files = pipeline.run_project(project, use_cache=False)
    for key in pipeline.MODULES:
        assert key in ctx.bundle, key
    assert "flagged_blocks_leapfrog.csv" in files
    bundle = json.loads(files["audit_bundle.json"].read_text(encoding="utf-8"))
    for key in ("columns", "geometry", "density", "grades", "classification", "support"):
        assert key in bundle
    roles = [i["role"] for i in bundle["metadata"]["inputs"]]
    assert roles == ["block_model"]
    assert bundle["metadata"]["units"]["tonnage"] == "t"


def test_run_checks_order_and_geometry_first(tmp_path):
    m = make_model("regular", seed=3)
    m.write(tmp_path)
    cfg = config.from_dict(m.config_dict(), base_dir=tmp_path)
    ctx = prepare(cfg, use_cache=False)
    pipeline.run_checks(ctx, ["grades"])  # geometry is added automatically
    assert "geometry" in ctx.bundle and "grades" in ctx.bundle
    with pytest.raises(ValueError, match="Unknown"):
        pipeline.run_checks(ctx, ["nope"])


def test_cli_run(project, capsys):
    assert main(["run", str(project), "--no-cache"]) == 0
    out = capsys.readouterr().out
    assert "blocks checked" in out and "FLAG_SG_ANOMALY" in out
    assert "audit_bundle.json" in out


def test_cli_demo_and_open(tmp_path, capsys, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))
    assert main(["demo", str(tmp_path / "demo"), "--open"]) == 0
    out = capsys.readouterr().out
    assert "made-up block model" in out and "BM_QAQC_Report.html" in out
    assert len(opened) == 1 and opened[0].endswith("BM_QAQC_Report.html")


def test_cli_run_missing_settings_file(tmp_path, capsys):
    assert main(["run", str(tmp_path / "nope.yaml")]) == 2
    assert "settings file was not found" in capsys.readouterr().err


def test_cli_run_bad_config(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("project_name: x\npaths: {block_model_csv: x.csv}\nmodle: {}\n")
    assert main(["run", str(bad)]) == 2
    assert "not recognised" in capsys.readouterr().err


def test_no_domain_column_runs_as_one_domain(tmp_path):
    """Every check and the report work; the whole model is one domain and a warning says so."""
    path = make_demo_project(tmp_path / "demo", kind="sub_blocked", style="datamine")
    csv = path.parent / "block_model.csv"
    pd.read_csv(csv, keep_default_na=False).drop(columns="KZONE").to_csv(csv, index=False)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["elements"]["cu"]["domains"] = ["OX"]  # settings for single domains are ignored
    data["density"] = {"domain_ranges": {"OX": [1, 2]}}
    data["target_wireframe_volumes"] = {"OX": 1000}
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    ctx, files = pipeline.run_project(path)
    found = [w for w in ctx.warnings if "No domain column was found" in w.message]
    assert [w.severity for w in found] == ["warning"]
    assert "'LITH'" in found[0].message
    for table in (
        ctx.bundle["density"]["by_domain"],
        ctx.bundle["grades"]["elements"]["cu"]["by_domain"],
    ):
        assert [r["domain"] for r in table] == ["(all blocks)"]
    assert ctx.bundle["grades"]["elements"]["cu"]["by_domain"][0]["status"] == "estimated"
    assert "wireframe_volumes" not in ctx.bundle["geometry"]
    assert "(all blocks)" in files["BM_QAQC_Report.html"].read_text(encoding="utf-8")
