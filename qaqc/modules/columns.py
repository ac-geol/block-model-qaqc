"""Column summary: what is in every column of the file.

- Number columns: the lowest and highest value.
- Category columns (codes and text): every different value and how many blocks have it.

This covers all columns and all rows of the file, including columns no check uses, air blocks
and rows switched off by a selection column. Nothing is flagged: it is for people to read.

How a column is sorted into one or the other:

1. ``column_summary: as_categories`` and ``as_numbers`` in the settings always win.
2. Domain, classification, search pass, estimation status and selection are categories. Other
   columns the tool recognises (coordinates, density, grades, ...) are numbers.
3. A column no check uses is a category if most of its values are text, or if its numbers are
   all whole and it has no more than ``max_number_codes`` different values.

Placeholders such as -99 are left out of the minimum and maximum and counted on their own, so
they cannot hide the real range.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Any

from qaqc.schema import normalize_name
from qaqc.tally import VALUE_LIMIT

if TYPE_CHECKING:
    from qaqc.config import ProjectConfig
    from qaqc.context import AuditContext

MODULE = "columns"

CATEGORY_ROLES = {"domain", "classif", "selection", "pass_num", "status"}
CODE_ROLES = {"domain", "classif"}  # -99 is kept as a code here, as in the checks
MAX_VALUES_SHOWN = 200
MAX_TEXT_SHOWN = 5


def _number(text: str) -> float | None:
    """The number written in ``text``, or None if it is not a plain number."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) and "_" not in text else None


def _is_placeholder(value: float, cfg: ProjectConfig) -> bool:
    return abs(value) >= cfg.sentinels.abs_threshold or any(
        abs(value - s) <= 1e-9 * abs(s) for s in cfg.sentinels.numeric
    )


def _code_counts(values: dict[str, int], cfg: ProjectConfig) -> Counter[str]:
    """Number codes without placeholders; ``1`` and ``1.0`` are counted together."""
    out: Counter[str] = Counter()
    for text, n in values.items():
        value = _number(text)
        if value is None:
            out[text] += n
        elif not _is_placeholder(value, cfg):
            out[str(int(value)) if value.is_integer() else text] += n
    return out


def _by_count(counts: dict[str, int]) -> list[list[Any]]:
    """[value, blocks] pairs, most common first."""
    return [[v, n] for v, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def _is_category(t: dict[str, Any], roles: set[str], cfg: ProjectConfig) -> bool:
    name = normalize_name(t["column"])
    if name in {normalize_name(c) for c in cfg.column_summary.as_categories}:
        return True
    if name in {normalize_name(c) for c in cfg.column_summary.as_numbers}:
        return False
    if roles:
        return bool(roles & CATEGORY_ROLES)
    if t["not_numbers"] > t["numbers"]:
        return True
    if t["values"] is None:
        return False
    codes = _code_counts(t["values"], cfg)
    whole = all((v := _number(c)) is None or v.is_integer() for c in codes)
    return whole and len(codes) <= cfg.column_summary.max_number_codes


def _roles(ctx: AuditContext) -> dict[str, dict[str, str]]:
    """Column in the file -> {role: plain-language label}."""
    log = ctx.schema.resolution_log
    labels = ctx.schema.describe()["What it is"] if log else []
    out: dict[str, dict[str, str]] = {}
    for entry, label in zip(log, labels, strict=True):
        out.setdefault(entry["column"], {})[entry["standard"].rpartition(".")[2]] = label
    return out


def _category(t: dict[str, Any], roles: set[str], cfg: ProjectConfig) -> dict[str, Any]:
    keep_as_written = bool(roles & CODE_ROLES) or t["not_numbers"] > t["numbers"]
    placeholders = t["text_placeholders"]
    counts = t["values"]
    if not keep_as_written:
        placeholders += t["number_placeholders"]
        counts = None if counts is None else _code_counts(counts, cfg)
    return {
        "different_values": None if counts is None else len(counts),  # None = over VALUE_LIMIT
        "placeholders": placeholders,
        "values": [] if counts is None else _by_count(counts),
    }


def run(ctx: AuditContext) -> None:
    """Summarise every column of the file into ``ctx.bundle["columns"]``."""
    with ctx.timed(MODULE):
        cfg = ctx.cfg
        roles = _roles(ctx)
        numbers: list[dict[str, Any]] = []
        categories: list[dict[str, Any]] = []
        empty: list[str] = []
        for t in ctx.column_tallies:
            col = t["column"]
            if t["numbers"] + t["not_numbers"] == 0:
                # a comma at the end of each line makes an extra column with no name: ignore it
                if t["filled"] or not col.startswith("(no name"):
                    empty.append(col)
                continue
            mine = roles.get(col, {})
            base = {
                "column": col,
                "used_as": "; ".join(mine.values()) or None,
                "missing": t["rows"] - t["filled"],
            }
            if _is_category(t, set(mine), cfg):
                categories.append(base | _category(t, set(mine), cfg))
                continue
            text = t["text_values"]
            numbers.append(
                base
                | {
                    "min": t["min"],
                    "max": t["max"],
                    "placeholders": t["text_placeholders"] + t["number_placeholders"],
                    "not_numbers": t["not_numbers"],
                    "text_values": [] if text is None else _by_count(text)[:MAX_TEXT_SHOWN],
                }
            )
        known = {normalize_name(t["column"]) for t in ctx.column_tallies}
        asked = cfg.column_summary.as_categories + cfg.column_summary.as_numbers
        for name in asked:
            if normalize_name(name) not in known:
                ctx.warn(
                    "warning",
                    MODULE,
                    f"'{name}' is listed under column_summary in the settings, but the file has "
                    "no column with that name.",
                )
        ctx.bundle[MODULE] = {
            "rows": ctx.column_tallies[0]["rows"] if ctx.column_tallies else 0,
            "categories": categories,
            "numbers": numbers,
            "empty": empty,
        }


# --------------------------------------------------------------------------- text for tables


def number_text(value: float | None) -> str:
    """A minimum or maximum, short but with whole coordinates in full."""
    if value is None:
        return "–"
    if value != 0 and (abs(value) >= 1e15 or abs(value) < 1e-4):
        return f"{value:.4g}"
    if abs(value) >= 1e5:
        text = f"{value:,.3f}"
        return text.rstrip("0").rstrip(".")
    return f"{value:,.6g}"


def values_text(pairs: list[list[Any]], limit: int = MAX_VALUES_SHOWN) -> str:
    """``SUL (703), OX (633)``: each value and its number of blocks."""
    text = ", ".join(f"{v} ({n:,})" for v, n in pairs[:limit])
    more = len(pairs) - limit
    return f"{text}, and {more:,} more" if more > 0 else text


def category_text(entry: dict[str, Any]) -> tuple[str, str]:
    """How many different values a category column has, and the list of them."""
    n = entry["different_values"]
    if n is None:
        return f"more than {VALUE_LIMIT:,}", "Too many different values to list"
    return f"{n:,}", values_text(entry["values"])
