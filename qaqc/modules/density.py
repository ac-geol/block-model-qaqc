"""Density checks (spec 7.3).

Air blocks are left out. Waste blocks are checked when ``density.check_waste`` is true.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from qaqc.config import DEFAULT_DENSITY_RANGE
from qaqc.stats import weighted_summary
from qaqc.units import IMPERIAL, METRIC, measure_units

if TYPE_CHECKING:
    from qaqc.context import AuditContext

MODULE = "density"
NO_DOMAIN = "(no domain)"

FLAG_TEXT = {
    "FLAG_SG_ANOMALY": "Density is missing, or outside the allowed range for the block's domain",
}


def _domain_labels(ctx: AuditContext) -> np.ndarray:
    if "domain" not in ctx.bm.columns:
        return np.full(len(ctx.bm), NO_DOMAIN, dtype=object)
    return ctx.bm["domain"].astype(object).fillna(NO_DOMAIN).to_numpy()


def _check_units(ctx: AuditContext, sg: np.ndarray, outside: np.ndarray) -> None:
    """Warn when the density values or limits look like they are in another unit.

    Tonnage is volume x density, so density in the wrong unit makes every tonnage wrong (about
    32 times too high for t/m3 values in an imperial project).
    """
    if not sg.size:
        return
    here = measure_units(ctx.cfg)
    other = METRIC if here is IMPERIAL else IMPERIAL
    median = float(np.median(sg))

    def fits(system: str) -> bool:
        lo, hi = DEFAULT_DENSITY_RANGE[system]
        return lo <= median <= hi

    looks_like = None
    if not fits(here.system):
        if fits(other.system):
            looks_like = other.density
        elif here is IMPERIAL and 1 / 0.175 <= median <= 1 / 0.045:
            looks_like = "ft³ per short ton (a tonnage factor)"
    if looks_like:
        ctx.warn(
            "error",
            MODULE,
            f"Density looks like {looks_like}, not {here.density}: the middle value is "
            f"{median:.4g}. The settings file says units: {here.system}, so tonnage and "
            "contained metal are probably wrong. Check units: in the settings file, or convert "
            f"the density column to {here.density}.",
        )
    elif fits(here.system) and outside.mean() > 0.5:
        ctx.warn(
            "warning",
            MODULE,
            f"Most blocks are outside the allowed density range. The densities look right for "
            f"{here.density}, so check that density: range in the settings file is written in "
            f"{here.density}.",
        )


def run(ctx: AuditContext) -> None:
    """Run the density checks."""
    with ctx.timed(MODULE):
        bm, cfg = ctx.bm, ctx.cfg
        ctx.flags.register("FLAG_SG_ANOMALY", FLAG_TEXT["FLAG_SG_ANOMALY"], MODULE)
        result: dict[str, Any] = {}
        if "sg" not in bm.columns:
            ctx.warn("error", MODULE, "No density column was found; density checks skipped.")
            result["skipped"] = "no density column"
            ctx.bundle[MODULE] = result
            return

        analysed = ctx.analysis_mask
        dom = _domain_labels(ctx)
        waste = np.isin(dom, list(cfg.domains.waste_codes))
        checked = analysed & (np.ones_like(waste) if cfg.density.check_waste else ~waste)
        sg = bm["sg"].to_numpy(dtype=np.float64)

        # --- out-of-range flag -------------------------------------------------------------
        lo = np.full(len(bm), cfg.density_range[0])
        hi = np.full(len(bm), cfg.density_range[1])
        for code, (b_lo, b_hi) in cfg.density.domain_ranges.items():
            m = dom == code
            lo[m], hi[m] = b_lo, b_hi
        missing = checked & ~np.isfinite(sg)
        with np.errstate(invalid="ignore"):
            low = checked & (sg < lo)
            high = checked & (sg > hi)
        ctx.flags.set("FLAG_SG_ANOMALY", missing | low | high)
        result["anomalies"] = {
            "missing": int(missing.sum()),
            "low": int(low.sum()),
            "high": int(high.sum()),
            "blocks_checked": int(checked.sum()),
            "waste_checked": bool(cfg.density.check_waste),
            "default_range": list(cfg.density_range),
            "domain_ranges": {k: list(v) for k, v in cfg.density.domain_ranges.items()},
        }

        known = checked & np.isfinite(sg)
        _check_units(ctx, sg[known], (low | high)[known])

        # --- table by domain (volume-weighted) ---------------------------------------------
        vol = bm["_VOL"].to_numpy(dtype=np.float64) if "_VOL" in bm.columns else None
        table = []
        for code in sorted(set(dom[analysed])):
            m = analysed & (dom == code)
            summ = weighted_summary(sg[m], None if vol is None else vol[m])
            table.append(
                {
                    "domain": code,
                    "blocks": int(m.sum()),
                    "missing": int((m & ~np.isfinite(sg)).sum()),
                    "min": summ["min"],
                    "p10": summ["p10"],
                    "p50": summ["p50"],
                    "mean_volume_weighted": summ["mean"],
                    "p90": summ["p90"],
                    "max": summ["max"],
                    "sd": summ["sd"],
                    "is_constant": bool(summ["count"] > 0 and summ["sd"] <= 1e-9),
                }
            )
        result["by_domain"] = table

        result["flags"] = {"FLAG_SG_ANOMALY": ctx.flags.counts()["FLAG_SG_ANOMALY"]}
        ctx.bundle[MODULE] = result
