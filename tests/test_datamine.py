"""Reading Datamine .dm files. The files are made here; no real model is kept in the project."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from synthetic import make_model

from qaqc import config, datamine, io, schema


def write_dm(path, table, constants=(), word="<f8", description="made for a test"):
    """Write a table as a .dm file. ``constants`` are columns stored once, in the header."""
    size = np.dtype(word).itemsize

    def number(v):
        return np.array([-1e30 if pd.isna(v) else v], dtype=word).tobytes()

    def text(s, words):
        raw = str(s).encode("cp1252").ljust(4 * words)[: 4 * words]
        return b"".join(raw[4 * i : 4 * i + 4].ljust(size) for i in range(words))

    fields, stored, position = [], [], 0
    for name in table.columns:
        col = table[name]
        is_text = not pd.api.types.is_numeric_dtype(col)
        col = col.fillna("") if is_text else col
        parts = max(1, -(-int(col.astype(str).str.len().max()) // 4)) if is_text else 1
        first = position + 1
        constant = name in constants
        if not constant:
            position += parts
            stored.append((col, is_text, parts))
        for part in range(parts):
            if len(name) > 8:  # the way Leapfrog writes long names
                n = name.encode().ljust(24)
                names, mark, unit = n[:4] + n[8:12] + n[4:8] + n[12:16], b"N   LONG", n[16:24]
            else:
                names, unit = text(name, 2), text("", 1)
                mark = (b"A   " if is_text else b"N   ").ljust(size, b"\0")
            if is_text:
                default = text(col.iloc[0], parts)[part * size : (part + 1) * size]
            else:
                default = number(col.iloc[0] if constant else np.nan)
            place = number(0 if constant else first + part) + number(part + 1)
            fields.append(names + mark + place + unit + default)
    per_page = 508 // position
    pages = -(-len(table) // per_page)
    counts = [456789 if size == 8 else 980407, len(fields), pages + 1]
    counts.append(len(table) - (pages - 1) * per_page)
    head = text("", 4) + text(description, 16) + text("", 2) + number(0) * 2
    head += b"".join(number(c) for c in counts) + b"".join(fields)
    out = [head.ljust(512 * size, b"\0")]
    rows = [
        b"".join(text(c.iloc[i], p) if is_text else number(c.iloc[i]) for c, is_text, p in stored)
        for i in range(len(table))
    ]
    for p in range(pages):
        out.append(b"".join(rows[p * per_page : (p + 1) * per_page]).ljust(512 * size, b"\0"))
    path.write_bytes(b"".join(out))
    return path


def _table(n=300):
    rng = np.random.default_rng(1)
    t = pd.DataFrame(
        {
            "XC": 500012.3456789012 + 5.0 * np.arange(n),
            "YC": 7000123.456789012,
            "ZC": 321.0123456789,
            "XINC": 5.0,
            "KZONE": np.resize(["OX", "SULPHIDE_EAST", "FRÊNE", ""], n),
            "DENSITY": rng.uniform(2.5, 3.5, n),
            "CU": rng.uniform(0, 3, n),
        }
    )
    t.loc[3, "CU"] = np.nan
    t.loc[4, "CU"] = -99
    return t


def _read(path, tmp_path, use_cache=False, **extra):
    paths = {"block_model": str(path), "cache_dir": str(tmp_path / "cache")}
    cfg = config.from_dict({"project_name": "t", "paths": paths, **extra})
    return io.read_block_model(cfg, schema.resolve_file(path, cfg), use_cache=use_cache)


@pytest.mark.parametrize("word", ["<f8", ">f8", "<f4", ">f4"])
def test_values(tmp_path, word):
    t = _table()
    path = write_dm(tmp_path / "bm.dm", t, constants=("XINC", "ZC"), word=word)
    bm, report = _read(path, tmp_path)
    exact = np.dtype(word[1:])
    assert report["rows_read"] == len(t)
    for name, col in {"x": "XC", "y": "YC", "z": "ZC", "dx": "XINC"}.items():
        # single precision numbers are read as their shortest text, so allow the last digit
        tol = 0 if exact.itemsize == 8 else 0.5
        np.testing.assert_allclose(bm[name], t[col], rtol=0, atol=tol)
    cu = t["CU"].mask(t["CU"] == -99).astype(np.float32)
    np.testing.assert_array_equal(bm["cu"], cu)
    assert report["sentinel_replacements"] == {"CU": 1}  # -99; an empty value is not counted
    domain = bm["domain"].astype(object)
    assert domain[:3].tolist() == ["OX", "SULPHIDE_EAST", "FRÊNE"]
    assert pd.isna(domain[3])


def test_first_page_only_is_needed_for_column_matching(tmp_path):
    path = write_dm(tmp_path / "bm.DM", _table(), description="Resource model, June")
    h = schema.prescan(path)
    assert h.columns == list(_table().columns)
    assert h.raw_text == "Resource model, June"
    assert h.detected_software == "datamine"
    assert "300 blocks" in h.detection_reason


def test_long_leapfrog_name(tmp_path):
    t = _table().rename(columns={"CU": "ID, Cu_pct in GM: Ore"})
    info = datamine.read_info(write_dm(tmp_path / "bm.dm", t))
    assert info.columns[-1].name == "ID, Cu_pct in GM: Ore"


def test_batches_join_up(tmp_path):
    info = datamine.read_info(write_dm(tmp_path / "bm.dm", _table()))
    pieces = list(datamine.read_batches(info, pages_per_batch=1))
    assert len(pieces) == info.pages - 1 > 1
    x = np.concatenate([p[0].cast("float64").to_numpy(zero_copy_only=False) for p in pieces])
    np.testing.assert_array_equal(x, _table()["XC"])


@pytest.mark.parametrize("kind", ["regular", "sub_blocked", "percentage"])
def test_same_result_as_csv(tmp_path, kind):
    """The same model as .dm and as CSV gives the same table and the same column summary."""
    m = make_model(kind, style="datamine")
    m.write(tmp_path)
    raw = pd.read_csv(tmp_path / "block_model.csv", keep_default_na=False, na_values=[""])
    # a .dm number column cannot hold text, so text placeholders are left out of both files
    for c in raw.columns:
        numbers = pd.to_numeric(raw[c], errors="coerce")
        if numbers.notna().mean() > 0.3 or raw[c].isna().all():
            raw[c] = numbers.mask(numbers.abs() >= 1e29)  # -1e30 is an empty value in a .dm
    csv = tmp_path / "same.csv"
    raw.to_csv(csv, index=False)
    dm = write_dm(tmp_path / "same.dm", raw, constants=("XMORIG", "YMORIG", "ZMORIG", "NX"))
    a, ra = _read(csv, tmp_path)
    b, rb = _read(dm, tmp_path)
    pd.testing.assert_frame_equal(a, b)
    assert ra["sentinel_replacements"] == rb["sentinel_replacements"]
    for x, y in zip(ra["column_tallies"], rb["column_tallies"], strict=True):
        for key in ("column", "rows", "filled", "numbers", "not_numbers", "min", "max"):
            assert x[key] == y[key], (x["column"], key)


def test_cache(tmp_path):
    path = write_dm(tmp_path / "bm.dm", _table())
    first, _ = _read(path, tmp_path, use_cache=True)
    again, report = _read(path, tmp_path, use_cache=True)
    assert report["from_cache"]
    pd.testing.assert_frame_equal(first, again)


def test_rotated_model_is_reported(tmp_path):
    t = _table().assign(ANGLE1=30.0)
    for constants in ((), ("ANGLE1",)):
        path = write_dm(tmp_path / "bm.dm", t, constants=constants)
        assert schema.prescan(path).parsed == {"rotation": {"azimuth_deg": 30.0}}


def _error(path):
    with pytest.raises(schema.SchemaError) as err:
        schema.prescan(path)
    return str(err.value)


def test_messages_for_files_that_cannot_be_read(tmp_path):
    path = tmp_path / "bm.dm"
    path.write_text("XC,YC,ZC\n" * 2000)
    assert "does not look like a Datamine" in _error(path)
    path.write_bytes(b"")
    assert "does not look like a Datamine" in _error(path)
    (tmp_path / "bm.dmx").write_bytes(b"PK")
    assert ".dmx format" in _error(tmp_path / "bm.dmx")

    good = write_dm(path, _table()).read_bytes()
    path.write_bytes(good[: 4096 * 2])
    assert "incomplete" in _error(path)

    many = pd.DataFrame({f"C{i}": [1.0, 2.0] for i in range(60)})
    assert len(datamine.read_info(write_dm(path, many)).columns) == 60
    page = bytearray(good)
    page[25 * 8 : 26 * 8] = np.array([90.0], "<f8").tobytes()
    path.write_bytes(bytes(page))
    assert "90 fields" in _error(path)


def test_unknown_text_storage_stops(tmp_path):
    path = write_dm(tmp_path / "bm.dm", _table())
    data = bytearray(path.read_bytes())
    row_word = 4  # KZONE, first part, first row
    data[4096 + row_word * 8 : 4096 + row_word * 8 + 8] = b"SULPHIDE"
    path.write_bytes(bytes(data))
    with pytest.raises(io.ReadError, match="KZONE"):
        _read(path, tmp_path)


def test_old_setting_name_still_works():
    for name in ("block_model", "block_model_csv"):
        cfg = config.from_dict({"project_name": "t", "paths": {name: "a.dm"}})
        assert cfg.paths.block_model.name == "a.dm"
