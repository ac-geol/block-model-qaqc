"""Volumes, tonnes, model extents and the percentage check (spec 7.2).

Works out the volume and tonnes of every block, which the other checks use, and the totals and
extents of the model. Percentage models are also checked for percentages below 0 or above 100%,
one block at a time and added up per parent cell. The other grid checks (duplicates, off-grid
blocks, overfilled parents, sub-block grades) were removed in December 2026 (DECISIONS.md 66).

Air blocks are included in the percentage check but not in volumes, tonnes or statistics
(DECISIONS.md 19).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from qaqc.grid import NO_CELL, SIZE_COLS

if TYPE_CHECKING:
    from qaqc.context import AuditContext

MODULE = "geometry"

FLAG_PCT = "FLAG_PCT_ANOMALY"
FLAG_PCT_TEXT = (
    "Percentage is below 0 or above 100%, or the percentages in this parent cell add up to more "
    "than 100%"
)


def parent_codes(bm: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """A whole number per parent cell (I, J, K) for the given rows; -1 for other rows."""
    out = np.full(len(bm), -1, dtype=np.int64)
    if not rows.any():
        return out
    ijk = [bm[c].to_numpy()[rows].astype(np.int64) for c in ("_I", "_J", "_K")]
    lo = [a.min() for a in ijk]
    span = [a.max() - m + 1 for a, m in zip(ijk, lo, strict=True)]
    key = ((ijk[0] - lo[0]) * span[1] + (ijk[1] - lo[1])) * span[2] + (ijk[2] - lo[2])
    out[rows] = pd.factorize(key)[0]
    return out


def _sizes(ctx: AuditContext) -> list[np.ndarray]:
    """Block size along each axis (the size column, or the parent size where missing)."""
    out = []
    for col, step in zip(SIZE_COLS, ctx.grid.parent_size, strict=True):
        if col in ctx.bm.columns:
            v = ctx.bm[col].to_numpy(dtype=np.float64)
            out.append(np.where(np.isfinite(v), v, step))
        else:
            out.append(np.full(len(ctx.bm), step, dtype=np.float64))
    return out


def _volume(ctx: AuditContext) -> np.ndarray:
    grid, bm = ctx.grid, ctx.bm
    if grid.model_type != "percentage":
        sx, sy, sz = _sizes(ctx)
        return sx * sy * sz
    vol = np.full(len(bm), grid.parent_volume, dtype=np.float64)
    scale = 100.0 if grid.pct_scale == "percent" else 1.0
    for factor in ctx.cfg.model.volume_factors:
        if factor == "pct":
            vol = vol * bm["_PCT"].to_numpy(dtype=np.float64)
        elif factor in bm.columns:
            vol = vol * bm[factor].to_numpy(dtype=np.float64) / scale
        else:
            ctx.warn(
                "warning",
                MODULE,
                f"'{factor}' is listed in model: volume_factors but no such column was found; "
                "it is not used in block volumes.",
            )
    return vol


def _bounding_box(ctx: AuditContext, rows: np.ndarray) -> dict[str, list[float]]:
    sizes = _sizes(ctx)
    box = {}
    for n, axis in enumerate(("x", "y", "z")):
        c = ctx.bm[axis].to_numpy(dtype=np.float64)[rows]
        s = sizes[n][rows]
        box[axis] = [float(np.min(c - s / 2)), float(np.max(c + s / 2))] if c.size else []
    return box


def run(ctx: AuditContext) -> None:
    """Work out volumes, tonnes and totals, and check percentages.

    Adds ``_VOL`` and ``_TONNES`` to ``ctx.bm``.
    """
    with ctx.timed(MODULE):
        bm, grid, cfg = ctx.bm, ctx.grid, ctx.cfg
        has_cell = bm["_I"].to_numpy() != NO_CELL
        analysed = ctx.analysis_mask
        result: dict[str, Any] = {"model_type": grid.model_type}

        # --- volume and tonnes -------------------------------------------------------------
        vol = _volume(ctx)
        bm["_VOL"] = vol
        if "sg" in bm.columns:
            bm["_TONNES"] = vol * bm["sg"].to_numpy(dtype=np.float64)
        else:
            bm["_TONNES"] = np.full(len(bm), np.nan)
            ctx.warn(
                "error",
                MODULE,
                "No density column was found, so tonnage cannot be worked out. Results that "
                "should be weighted by tonnage are weighted by volume instead.",
            )

        # --- parent cells ------------------------------------------------------------------
        pcodes = parent_codes(bm, has_cell)
        n_parents = int(pcodes.max(initial=-1)) + 1
        if grid.model_type == "percentage":
            ctx.flags.register(FLAG_PCT, FLAG_PCT_TEXT, MODULE)
            p = bm["_PCT"].to_numpy(dtype=np.float64)
            row_bad = has_cell & ((p < 0) | (p > 1))
            psum = np.bincount(
                pcodes[has_cell], weights=np.nan_to_num(p[has_cell]), minlength=n_parents
            )
            sum_bad_parent = psum > 1 + cfg.tolerances.overfill_frac
            sum_bad = has_cell & sum_bad_parent[np.maximum(pcodes, 0)]
            ctx.flags.set(FLAG_PCT, row_bad | sum_bad)
            result["percentage"] = {
                "rows_out_of_range": int(row_bad.sum()),
                "parent_cells_over_100pct": int(sum_bad_parent.sum()),
                "blocks_in_parent_cells_over_100pct": int(sum_bad.sum()),
                "rows_missing_pct": int((has_cell & ~np.isfinite(p)).sum()),
            }
            if result["percentage"]["rows_missing_pct"]:
                ctx.warn(
                    "warning",
                    MODULE,
                    f"{result['percentage']['rows_missing_pct']:,} block(s) have no percentage "
                    "value; their volume is unknown.",
                )

        # --- wireframe volumes -------------------------------------------------------------
        targets = cfg.target_wireframe_volumes
        if targets:
            dom = bm["domain"].astype(object).to_numpy() if "domain" in bm.columns else None
            table = []
            for code, target in targets.items():
                m = analysed & (dom == code) if dom is not None else analysed & False
                model_vol = float(np.nansum(vol[m]))
                diff = model_vol - target
                table.append(
                    {
                        "domain": code,
                        "model_volume": model_vol,
                        "wireframe_volume": float(target),
                        "difference_volume": diff,
                        "difference_pct": diff / target * 100.0 if target else float("nan"),
                    }
                )
            result["wireframe_volumes"] = table

        # --- totals ------------------------------------------------------------------------
        tonnes = bm["_TONNES"].to_numpy(dtype=np.float64)
        result["bounding_box"] = _bounding_box(ctx, has_cell)
        result["bounding_box_note"] = "Unrotated model: model and real-world boxes are the same."
        result["parent_cells"] = n_parents
        result["total_volume"] = float(np.nansum(vol[analysed]))
        result["total_tonnes"] = float(np.nansum(tonnes[analysed]))
        result["blocks_analysed"] = int(analysed.sum())
        result["blocks_without_tonnes"] = int((analysed & ~np.isfinite(tonnes)).sum())
        result["blocks_without_coordinates"] = int((~has_cell).sum())
        result["excluded_rows"] = ctx.bundle.get("ingest", {}).get("excluded_rows", {})
        ctx.bundle[MODULE] = result
