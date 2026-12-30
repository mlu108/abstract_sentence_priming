"""Shared plot helpers and the accessors they use to read evaluation summaries."""

import matplotlib.pyplot as plt
import numpy as np


JS_COLORS = {
    "INCONTEXT.JS":   "#ff7f0e",
    "OTHERS_topK.JS": "#f4a259",
    "OTHERS_all.JS":  "#b04a02",
}


COND_ALIAS = {
    "within_const": "within_construction",
    "within-construction": "within_construction",
    "within_construction": "within_construction",
}


def _cond(c):
    return COND_ALIAS.get(c, c)


def _unwrap_summary(summary_like):
    """Allow either dict or [dict]."""
    if isinstance(summary_like, list) and summary_like:
        return summary_like[0]
    return summary_like


def _dkey(summary_like, direction, *, subspace_whole='whole'):
    """Return a direction key that exists in summary_like[subspace_whole]. Tolerates '->' vs '→'."""
    S = _unwrap_summary(summary_like)
    block = S.get(subspace_whole, {})
    if direction in block:
        return direction
    alt = direction.replace("->", "→") if "->" in direction else direction.replace("→", "->")
    return alt if alt in block else direction


def _swap_dir_for_within(direction: str) -> str:
    """For within_construction: A→B -> B→B -- the within_construction donor shares the
    *destination's* construction, so its rows are stored under "B→B" rather than "A→B".
    Generic over any construction pair (DO/PO, ACT/PAS, ...); tolerates '->' as well as '→'."""
    arrow = "→" if "→" in direction else ("->" if "->" in direction else None)
    if arrow is None:
        return direction
    _, B = direction.split(arrow, 1)
    return f"{B}{arrow}{B}"


def _get(summary_like, direction, condition, key, *, subspace_whole='whole', default=np.nan):
    """Safe getter: list/dict wrapper, condition normalization, within-construction direction swap, arrow tolerance."""
    try:
        S = _unwrap_summary(summary_like)
        cond = _cond(condition)
        dir_use = _swap_dir_for_within(direction) if cond == "within_construction" else direction
        dkey = _dkey(S, dir_use, subspace_whole=subspace_whole)
        block = S.get(subspace_whole, {}).get(dkey, {})
        val = block.get(cond, {}).get(key, default)
        return float(val) if isinstance(val, (int, float, np.floating)) else default
    except Exception:
        return default


def _finite(x):
    return isinstance(x, (int, float, np.floating)) and np.isfinite(x)


# ---- significance of the Lexical Effect (JS) ----------------------------------------------------
# JS divergence is >= 0 by construction, so "is it zero?" is tested with a one-sided one-sample
# t-test on the per-row JS values (H0: mean JS = 0, H1: mean JS > 0). Small p => the effect is
# reliably non-zero; large p => indistinguishable from zero. `samples` maps
# (direction_label, condition, metric) -> 1-D array of per-row JS values.
def js_samples_from_rows(rows):
    """Collect per-row JS values from the evaluation `rows` list (skips META rows)."""
    out = {}
    for r in rows:
        if r.get("direction_label") == "META":
            continue
        for k, v in r.items():
            if k.endswith(".JS") and isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                out.setdefault((r["direction_label"], r["condition"], k), []).append(float(v))
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


JS_NUMERIC_ZERO = 1e-8


def js_pvalue(samples, direction, condition, key, default=np.nan):
    """One-sided p-value that the mean JS for (direction, condition, key) is > 0. Applies the same
    condition alias / within-construction direction swap as `_get`, so it addresses exactly the
    bar that `_get` reads."""
    if not samples:
        return default
    from scipy import stats
    cond = _cond(condition)
    dir_use = _swap_dir_for_within(direction) if cond == "within_construction" else direction
    vals = None
    for d in {dir_use, dir_use.replace("→", "->"), dir_use.replace("->", "→")}:
        for c in {condition, cond, "within_const" if cond == "within_construction" else cond}:
            if (d, c, key) in samples:
                vals = samples[(d, c, key)]
                break
        if vals is not None:
            break
    if vals is None or len(vals) < 2:
        return default
    if float(np.mean(vals)) < JS_NUMERIC_ZERO:   # float-noise-level JS (e.g. identical distributions) counts as exactly 0
        return 1.0
    if np.ptp(vals) == 0:
        return 1.0 if vals[0] <= 0 else 0.0
    return float(stats.ttest_1samp(vals, 0.0, alternative="greater").pvalue)


def _fmt_p(p):
    if p is None or not np.isfinite(p):
        return ""
    return "p<0.001" if p < 1e-3 else f"p={p:.3f}"


def _annotate_p(ax, xs, heights, pvals, fontsize):
    """Write each bar's p-value (H0: JS = 0) just above the bar, rotated to fit narrow bars."""
    for x, h, p in zip(xs, heights, pvals):
        t = _fmt_p(p)
        if t and np.isfinite(h):
            ax.annotate(t, (x, h), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", rotation=90, fontsize=fontsize)


def plot_js_panels(summary_whole_patching,
                    direction="DO→PO",
                    conditions=None,
                    xlabels=None,
                    support_types=None,
                    series_labels=None,
                    suptitle=None,
                    figsize=(8, 4.5),
                    fontsize=12,
                    title_fontsize=16,
                    show=True,
                    savepath=None,
                    ymax=0.08,
                    subspace_whole='whole',
                    js_samples=None):
    """Plot Jensen-Shannon divergence for the given direction and conditions.
    `support_types` (defaults to all of INCONTEXT.JS/OTHERS_topK.JS/OTHERS_all.JS) selects
    which support type(s) get a bar -- pass a subset (e.g. ["OTHERS_all.JS"]) to plot fewer.
    `series_labels` (dict, e.g. {"INCONTEXT.JS": "in-context function words"}) overrides the
    legend label for a support type -- defaults to the raw metric name if absent/omitted.
    `xlabels` (defaults to `conditions`) controls what's drawn on the x-axis, so callers can
    relabel ticks without changing which condition each bar pulls from. `fontsize` sets the
    axis/tick/legend text size, `title_fontsize` sets the title size. `js_samples` (from
    `js_samples_from_rows`) enables writing, above each bar, the one-sided p-value that its mean JS
    is 0 (small p = significantly non-zero)."""
    if conditions is None:
        conditions = ["matched", "unmatched", "within_const"]
    if xlabels is None:
        xlabels = conditions

    metrics = support_types if support_types is not None else ["INCONTEXT.JS", "OTHERS_topK.JS", "OTHERS_all.JS"]
    x = np.arange(len(conditions), dtype=float)
    width = 0.24
    offsets = (np.arange(len(metrics)) - (len(metrics) - 1) / 2.0) * width

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    for mi, m in enumerate(metrics):
        vals = []
        for cond in conditions:
            v = _get(summary_whole_patching, direction, cond, m, subspace_whole=subspace_whole)
            vals.append(v if _finite(v) else np.nan)

        if not np.any(np.isfinite(vals)):
            continue

        xx = x + offsets[mi]
        label = series_labels.get(m, m) if series_labels else m
        ax.bar(xx, np.nan_to_num(vals, nan=np.nan), width=width,
               label=label, color=JS_COLORS[m], edgecolor="none")
        if js_samples:
            _annotate_p(ax, xx, vals, [js_pvalue(js_samples, direction, c, m) for c in conditions],
                        fontsize * 0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=fontsize * 0.8)
    ax.set_ylabel("Jensen–Shannon divergence", fontsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize)
    ax.set_ylim(0, ymax)
    ax.set_title(f"JS divergence — {direction}" if suptitle is None else suptitle, fontsize=title_fontsize)
    if len(ax.get_legend_handles_labels()[0]) > 1:
        ax.legend(loc="upper center", fontsize=fontsize * 0.75, frameon=True, framealpha=0.85,
                  facecolor="white", edgecolor="none")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.axhline(0, color="#999", lw=1)

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)
