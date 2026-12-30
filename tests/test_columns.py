"""Column summary: every column of the file, with its values or its range."""

from __future__ import annotations

import dataclasses
import io as stdio

import pandas as pd
import pytest
from conftest import KIND_STYLES
from synthetic import make_model

from qaqc import config, io, pipeline, report, schema
from qaqc.context import prepare
from qaqc.modules import columns

HEADER = "X,Y,Z,DOMAIN,SG,CU_PCT"


def _summary(tmp_path, extra: dict[str, list[str]], raw: bytes | None = None, **settings):
    """Summary of a small file: the needed columns plus ``extra`` ones."""
    n = len(next(iter(extra.values()))) if extra else 4
    head = ",".join([HEADER, *extra])
    rows = [
        ",".join([str(5 + 10 * i), "5", "5", "OX", "2.5", "1.0", *(v[i] for v in extra.values())])
        for i in range(n)
    ]
    path = tmp_path / "bm.csv"
    path.write_bytes(raw if raw is not None else "\n".join([head, *rows, ""]).encode("utf-8"))
    data = {
        "project_name": "t",
        "paths": {"block_model_csv": str(path), "cache_dir": str(tmp_path / "cache")},
        "model": {"parent_cell_size": [10, 10, 5]},
        **settings,
    }
    ctx = prepare(config.from_dict(data), use_cache=True)
    columns.run(ctx)
    return ctx


def _find(ctx, column: str) -> tuple[str, dict]:
    for kind in ("categories", "numbers"):
        for e in ctx.bundle["columns"][kind]:
            if e["column"] == column:
                return kind, e
    raise AssertionError(f"{column} is not in the summary")


@pytest.mark.parametrize("kind,style", KIND_STYLES)
def test_every_column_is_listed_and_matches_the_file(run_checks, kind, style):
    m = make_model(kind, style=style)
    ctx = run_checks(m, modules=("columns",))
    frame = pd.read_csv(
        stdio.StringIO(m.csv), skiprows=len(m.header_lines), dtype=str, keep_default_na=False
    )
    s = ctx.bundle["columns"]
    listed = [e["column"] for e in s["categories"] + s["numbers"]] + s["empty"]
    assert sorted(listed) == sorted(frame.columns)
    assert s["rows"] == len(frame)

    sentinels = {"", "-", "outside"}
    for e in s["categories"]:
        raw = frame[e["column"]].str.strip()
        want = raw[~raw.str.lower().isin(sentinels)].value_counts()
        got = dict(map(tuple, e["values"]))
        assert sum(got.values()) == want.sum(), e["column"]
        assert len(got) == len(want) == e["different_values"], e["column"]
    for e in s["numbers"]:
        v = pd.to_numeric(frame[e["column"]].str.strip(), errors="coerce")
        v = v[(v.abs() < 1e20) & (v != -99)]
        assert (e["min"], e["max"]) == (v.min(), v.max()), e["column"]
        assert e["missing"] == int((frame[e["column"]] == "").sum())


def test_planted_problems_show_up(run_checks):
    m = make_model("regular")
    ctx = run_checks(m, modules=("columns",))
    kind, cu = _find(ctx, m.columns["cu"])
    assert kind == "numbers" and (cu["min"], cu["max"]) == (-0.5, 40.0)
    assert cu["placeholders"] == 7
    assert cu["text_values"] == [["#VALUE!", 1]]
    kind, cls = _find(ctx, m.columns["classif"])
    assert kind == "categories" and ["PROV", 2] in cls["values"]


def test_how_unrecognised_columns_are_sorted(tmp_path):
    ctx = _summary(
        tmp_path,
        {
            "ROCK": ["10", "10.0", "20", "-99"],  # whole numbers: codes
            "MIXED": ["1", "2", "3A", "2"],  # mostly numbers, one text code
            "LITH": ["Ox", "OX", "Outside", ""],  # shown as written
            "RQD": ["10.5", "20", "30", "x"],  # numbers with a stray text
            "BLANK": ["", "", "", ""],
        },
    )
    kind, rock = _find(ctx, "ROCK")
    assert kind == "categories"
    assert rock["values"] == [["10", 2], ["20", 1]] and rock["placeholders"] == 1
    assert _find(ctx, "MIXED")[1]["values"] == [["2", 2], ["1", 1], ["3A", 1]]
    kind, lith = _find(ctx, "LITH")
    assert kind == "categories" and lith["values"] == [["OX", 1], ["Ox", 1]]
    assert (lith["missing"], lith["placeholders"]) == (1, 1)
    kind, rqd = _find(ctx, "RQD")
    assert kind == "numbers" and (rqd["min"], rqd["max"], rqd["not_numbers"]) == (10.5, 30.0, 1)
    assert ctx.bundle["columns"]["empty"] == ["BLANK"]


def test_settings_decide(tmp_path):
    extra = {"ROCK": ["1", "2", "3", "4"], "RQD": ["1.5", "2.5", "1.5", "4"]}
    ctx = _summary(
        tmp_path,
        extra,
        column_summary={"as_numbers": ["rock"], "as_categories": ["RQD", "NOPE"]},
    )
    assert _find(ctx, "ROCK")[0] == "numbers"
    assert _find(ctx, "RQD")[1]["values"][0] == ["1.5", 2]
    assert any("'NOPE'" in w.message for w in ctx.warnings)
    ctx = _summary(tmp_path, extra, column_summary={"max_number_codes": 3})
    assert _find(ctx, "ROCK")[0] == "numbers"


def test_same_summary_from_the_cached_copy(tmp_path):
    extra = {"ROCK": ["1", "2", "2", ""]}
    first, second = _summary(tmp_path, extra), _summary(tmp_path, extra)
    assert not first.bundle["ingest"]["from_cache"] and second.bundle["ingest"]["from_cache"]
    assert first.bundle["columns"] == second.bundle["columns"]


def test_repeated_and_nameless_columns(tmp_path):
    raw = f"{HEADER},NOTE,NOTE,\n5,5,5,OX,2.5,1.0,a,b,\n15,5,5,OX,2.5,1.0,a,c,\n".encode()
    ctx = _summary(tmp_path, {}, raw=raw)
    assert _find(ctx, "NOTE")[1]["values"] == [["a", 2]]
    assert _find(ctx, "NOTE (column 8)")[1]["different_values"] == 2
    assert ctx.bundle["columns"]["empty"] == []  # the comma at the end of each line


def test_accents_in_an_unused_column_do_not_stop_the_run(tmp_path):
    raw = f"{HEADER},NOTE\n5,5,5,OX,2.5,1.0,minéralisé\n15,5,5,OX,2.5,1.0,\n".encode("cp1252")
    ctx = _summary(tmp_path, {}, raw=raw)
    assert ctx.bundle["ingest"]["reader"] == "pyarrow"
    assert _find(ctx, "NOTE")[1]["values"] == [["minéralisé", 1]]


def test_too_many_values_to_list(tmp_path, monkeypatch):
    monkeypatch.setattr("qaqc.tally.VALUE_LIMIT", 3)
    ctx = _summary(tmp_path, {"ID": ["a", "b", "c", "d"]})
    kind, entry = _find(ctx, "ID")
    assert kind == "categories" and entry["different_values"] is None
    assert "Too many" in columns.category_text(entry)[1]


def test_both_readers_give_the_same_totals(tmp_path, monkeypatch):
    import pyarrow as pa

    m = make_model("sub_blocked", style="datamine")
    path = tmp_path / "bm.csv"
    path.write_text(m.csv, encoding="utf-8")
    cfg = config.from_dict(
        {"project_name": "t", "paths": {"block_model_csv": str(path)}}, base_dir=tmp_path
    )
    s = schema.resolve_file(path, cfg)
    fast = io.read_block_model(cfg, s, use_cache=False)[1]["column_tallies"]

    def broken(*args, **kwargs):
        raise pa.ArrowInvalid("simulated failure")
        yield  # pragma: no cover

    monkeypatch.setattr(io, "_batches_pyarrow", broken)
    assert io.read_block_model(cfg, s, use_cache=False)[1]["column_tallies"] == fast


def test_number_and_value_text():
    assert columns.number_text(7000005.0) == "7,000,005"
    assert columns.number_text(500006.8301270189) == "500,006.83"
    assert columns.number_text(0.04777690206944998) == "0.0477769"
    assert columns.number_text(-0.5) == "-0.5"
    assert columns.number_text(None) == "–"
    pairs = [["A", 1200], ["B", 3], ["C", 1]]
    assert columns.values_text(pairs, limit=2) == "A (1,200), B (3), and 1 more"


def test_report_shows_values_and_escapes_them(tmp_path):
    m = make_model("regular", style="datamine")
    m = dataclasses.replace(m, csv=m.csv.replace("WEATHERED", "<b>odd</b>"))
    m.write(tmp_path)
    ctx = prepare(config.from_dict(m.config_dict(), base_dir=tmp_path), use_cache=False)
    pipeline.run_checks(ctx)
    text = report.write_report(ctx).read_text(encoding="utf-8")
    assert next(iter(report.TABS)) == "columns"
    assert "&lt;b&gt;odd&lt;/b&gt;\u00a0(" in text and "<b>odd</b>" not in text
