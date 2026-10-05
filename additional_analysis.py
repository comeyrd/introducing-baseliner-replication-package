"""
additional_analysis.py
"""

from __future__ import annotations

import ast
import logging
import re
import warnings
from pathlib import Path
from typing import NamedTuple, Optional, Sequence, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy.stats import wasserstein_distance, ks_2samp

logger = logging.getLogger("baseliner_analysis")

# --------------------------------------------------------------------------- #
# Export mode (singleton)
# --------------------------------------------------------------------------- #


class _ExportConfig:
    """Process-wide singleton: when `enabled`, every `plot_*` function
    auto-saves an SVG named after its title into `output_dir`. This is the
    ONLY way plots get saved -- there is no per-call save path anywhere."""
    enabled: bool = False
    output_dir: Path = Path("./figures")


def set_export(enabled: bool = True, output_dir: Optional[Union[str, Path]] = None) -> None:
    """Toggle export mode on/off for the whole module.

    Usage:
        set_export(True, "./thesis_figures")   # turn on, set folder
        set_export(True)                       # turn on, keep last/default folder
        set_export(False)                      # turn off
    """
    _ExportConfig.enabled = enabled
    if output_dir is not None:
        _ExportConfig.output_dir = Path(output_dir)
    if enabled:
        _ExportConfig.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Export mode ON -> saving SVGs to %s",
                    _ExportConfig.output_dir)
    else:
        logger.info("Export mode OFF")


def _slugify(text: str) -> str:
    """Turn a plot title into a filename stem. Spaces are fine on macOS/Linux
    -- only strip characters that actually break filesystems or shells."""
    text = text.replace("—", "-")
    text = re.sub(r'[/:\\?*"<>|]', "", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

BASELINE_TOOL = "baseliner"
EXCLUDED_TOOLS = {"minimal-inside"}

METRIC_COLUMNS = ("median", "mean", "wasserstein")
METRIC_LABELS = {
    "median": "Median",
    "mean": "Mean",
    "wasserstein": "1-Wasserstein (EMD)",
}

# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #


class ExperimentData(NamedTuple):
    """Bundle of the three aligned tables. Supports both attribute access
    (`exp.runs_df`) and tuple-unpacking (`e, r, s = exp`) for backward
    compatibility with notebook code."""

    exec_df: pd.DataFrame
    runs_df: pd.DataFrame
    samples_df: pd.DataFrame

    @property
    def cards(self) -> list:
        return sorted(self.exec_df["card"].dropna().unique().tolist())

    @property
    def tools(self) -> list:
        return sorted(self.exec_df["tool"].dropna().unique().tolist())

    @property
    def timestamps(self) -> list:
        return sorted(self.exec_df["timestamp_run"].dropna().unique().tolist())


def _parse_card(val):
    """executions.csv stores `card` as a stringified dict; pull out the
    human-readable GPU name. Leaves already-clean values untouched."""
    if isinstance(val, str) and val.strip().startswith("{"):
        try:
            return ast.literal_eval(val).get("name", val)
        except (ValueError, SyntaxError) as exc:
            logger.warning("Could not parse card field %r: %s", val, exc)
            return val
    return val


def load_experiment_data(data_dir: Union[str, Path]) -> ExperimentData:
    """Load and concatenate every `<timestamp>/{executions,runs,samples}.csv`
    folder under `data_dir` into three aligned tables.

    - `minimal-inside` executions are dropped entirely (per spec, they're
      the in-process wrapper around `minimal` and never a comparison target).
    - `card` is normalised to a clean GPU name string.
    - `runs_df` gets `tool` / `scenario` / `card` / `timestamp_run` merged in
      from `executions.csv` so it can be filtered/grouped on its own.
    """
    data_dir = Path(data_dir)
    ts_folders = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not ts_folders:
        raise FileNotFoundError(
            f"No timestamp sub-folders found under {data_dir}")

    execs, runs, samples = [], [], []
    for ts_path in ts_folders:
        required = ["executions.csv", "runs.csv", "samples.csv"]
        missing = [f for f in required if not (ts_path / f).exists()]
        if missing:
            logger.warning("Skipping %s, missing %s", ts_path.name, missing)
            continue

        e = pd.read_csv(ts_path / "executions.csv")
        e["timestamp_run"] = ts_path.name
        r = pd.read_csv(ts_path / "runs.csv")
        s = pd.read_csv(ts_path / "samples.csv")

        execs.append(e)
        runs.append(r)
        samples.append(s)

    exec_df = pd.concat(execs, ignore_index=True)
    runs_df = pd.concat(runs, ignore_index=True)
    samples_df = pd.concat(samples, ignore_index=True)

    exec_df = exec_df[~exec_df["tool"].isin(EXCLUDED_TOOLS)].copy()
    exec_df["card"] = exec_df["card"].apply(_parse_card)

    runs_df = runs_df.merge(
        exec_df[["execution_id", "tool", "scenario", "card", "timestamp_run"]],
        on="execution_id",
        how="inner",
        validate="many_to_one",
    )

    return ExperimentData(exec_df, runs_df, samples_df)


# --------------------------------------------------------------------------- #
# Deviation computation (Viz 1-4 / RQ1-4 data source)
# --------------------------------------------------------------------------- #


def compute_deviations(
    runs_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    target_tool: str,
    timestamp: Optional[str] = None,
    card: Optional[str] = None,
    min_samples: int = 2,
) -> pd.DataFrame:
    """Pair every Baseliner run against the matching `target_tool` run
    (same workload/scenario/card/timestamp_run) and compute the three
    deviation metrics (median, mean, 1-Wasserstein), both absolute (ms)
    and relative (% of Baseliner's median for that workload).

    Sign convention: `baseliner - target_tool`. Positive => Baseliner
    measured a smaller time than the reference tool.

    Returns one row per (workload, scenario, card, timestamp_run) pair,
    with columns:
        timestamp_run, workload, scenario, card, target_tool,
        nb_subkernels, median_base,
        diff_median_abs, diff_mean_abs, diff_wasserstein_abs,
        diff_median_rel, diff_mean_rel, diff_wasserstein_rel,
        run_id_base, run_id_tgt
    """
    df = runs_df
    if timestamp is not None:
        df = df[df["timestamp_run"] == timestamp]
    if card is not None:
        df = df[df["card"] == card]

    base = df[df["tool"] == BASELINE_TOOL]
    target = df[df["tool"] == target_tool]

    if base.empty or target.empty:
        logger.warning(
            "No data for pairing baseliner (%d rows) vs %s (%d rows) "
            "with timestamp=%r, card=%r",
            len(base), target_tool, len(target), timestamp, card,
        )
        return pd.DataFrame()

    join_keys = ["workload", "scenario", "timestamp_run", "card"]
    merged = pd.merge(base, target, on=join_keys, suffixes=("_base", "_tgt"))

    if merged.empty:
        return pd.DataFrame()

    dupes = merged.duplicated(subset=join_keys, keep=False)
    if dupes.any():
        warnings.warn(
            f"{dupes.sum()} duplicate (workload, scenario, timestamp_run, card) "
            f"matches found pairing baseliner -> {target_tool}. Check for repeated "
            "runs within the same timestamp folder; results may be inflated."
        )

    # --- vectorized scalar diffs -------------------------------------------------
    # target - baseliner (Positive => Baseliner is quicker/smaller time)
    merged["diff_median_abs"] = merged["median_ms_tgt"] - \
        merged["median_ms_base"]
    merged["diff_mean_abs"] = merged["mean_ms_tgt"] - merged["mean_ms_base"]

    # Relative difference (%)
    merged["diff_median_rel"] = merged["diff_median_abs"] / \
        merged["median_ms_base"] * 100
    merged["diff_mean_rel"] = merged["diff_mean_abs"] / \
        merged["mean_ms_base"] * 100

    # nb_subkernels is only populated by trace-based tools (nsys/rocprof); it's
    # NaN for baseliner/minimal rows. Take whichever side actually has it.
    merged["nb_subkernels"] = merged["nb_subkernels_tgt"].where(
        merged["nb_subkernels_tgt"].notna(), merged["nb_subkernels_base"]
    )

    # --- 1-Wasserstein needs the raw samples: build an O(1)-lookup index once ---
    samples_by_run = samples_df.groupby("run_id")["time_ms"].apply(np.asarray)

    def _wdist(row) -> float:
        a = samples_by_run.get(row["run_id_base"])
        b = samples_by_run.get(row["run_id_tgt"])
        if a is None or b is None or len(a) < min_samples or len(b) < min_samples:
            return np.nan
        return wasserstein_distance(a, b)

    # 1. Calculate the standard (non-negative) Wasserstein distance
    merged["diff_wasserstein_abs"] = merged.apply(_wdist, axis=1)

    # 2. Apply a sign based on the mean difference
    # (If diff_mean_abs >= 0, Baseliner is quicker -> multiply by 1)
    # (If diff_mean_abs < 0, Baseliner is slower -> multiply by -1)
    direction = np.where(merged["diff_mean_abs"] >= 0, 1, -1)
    merged["diff_wasserstein_abs"] = merged["diff_wasserstein_abs"] * direction

    # 3. Calculate relative difference
    merged["diff_wasserstein_rel"] = merged["diff_wasserstein_abs"] / \
        merged["median_ms_base"] * 100

    merged["target_tool"] = target_tool
    merged = merged.rename(columns={"median_ms_base": "median_base"})
    keep = [
        "timestamp_run", "workload", "scenario", "card", "target_tool",
        "nb_subkernels", "median_base",
        "diff_median_abs", "diff_mean_abs", "diff_wasserstein_abs",
        "diff_median_rel", "diff_mean_rel", "diff_wasserstein_rel",
        "run_id_base", "run_id_tgt",
    ]
    return merged[keep].reset_index(drop=True)


def compute_deviations_multi(
    runs_df: pd.DataFrame,
    samples_df: pd.DataFrame,
    target_tools: Sequence[str] = ("nsys", "rocprof", "minimal"),
    timestamp: Optional[str] = None,
    card: Optional[str] = None,
    min_samples: int = 2,
) -> pd.DataFrame:
    """Same as `compute_deviations`, run against several target tools and
    concatenated, so a single `dev_df` can be faceted/colored by
    `target_tool` (useful e.g. to put nsys and rocprof stability side by
    side on the same card, via `col='target_tool'` in a facet)."""
    frames = []
    for tool in target_tools:
        d = compute_deviations(
            runs_df, samples_df, target_tool=tool,
            timestamp=timestamp, card=card, min_samples=min_samples,
        )
        if not d.empty:
            frames.append(d)
        else:
            logger.info("No rows for target_tool=%s, skipping.", tool)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Small internal helpers
# --------------------------------------------------------------------------- #


def _save(fig_like, title: str, extra_artists=None):
    """Save `fig_like` as SVG under the export singleton's output_dir, named
    after `title`. No-op if export mode is off. This is the ONLY saving path
    in the whole module -- nothing else ever writes a figure to disk."""
    if not _ExportConfig.enabled:
        return

    save_path = _ExportConfig.output_dir / f"{_slugify(title)}.svg"

    if hasattr(fig_like, "savefig"):
        fig_like.savefig(
            save_path, format="svg", bbox_inches="tight",
            bbox_extra_artists=extra_artists,
        )
    elif hasattr(fig_like, "write_image"):  # plotly figure
        fig_like.write_image(save_path, format="svg")
    logger.info("Saved figure to %s", save_path)


def _require_single_card(df: pd.DataFrame, card_col: str = "card"):
    cards = df[card_col].dropna().unique()
    if len(cards) > 1:
        raise ValueError(
            f"Refusing to plot across multiple cards in one figure: {list(cards)}. "
            "Filter to a single `card` first (per the architecture-separation rule)."
        )


# --------------------------------------------------------------------------- #
# Viz 1 -- ECDF comparison for one fixed (workload, scenario), one execution
# --------------------------------------------------------------------------- #


def plot_viz1_ecdf(
    exp: Union[ExperimentData, tuple],
    timestamp: str,
    workload: str,
    scenario: str,
    card: str,
    clip_percentile: float = 99.5,
    ax: Optional[plt.Axes] = None,
    figsize=(8, 5),
):
    """ECDF of raw per-sample latencies for every tool, for one fixed
    (workload, scenario, card, timestamp_run) -- i.e. the "does baseliner
    see the same distribution as the reference tool" plot (RQ1).
    """
    runs_df, samples_df = exp.runs_df, exp.samples_df
    r = runs_df[
        (runs_df["timestamp_run"] == timestamp)
        & (runs_df["workload"] == workload)
        & (runs_df["scenario"] == scenario)
        & (runs_df["card"] == card)
    ]
    if r.empty:
        logger.warning("No runs for %s | %s | %s @ %s",
                       workload, scenario, card, timestamp)
        return None

    s = samples_df[samples_df["run_id"].isin(r["run_id"])].merge(
        r[["run_id", "tool"]], on="run_id"
    )
    if s.empty:
        logger.warning("Runs found but no samples for %s | %s | %s",
                       workload, scenario, card)
        return None

    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    sns.ecdfplot(data=s, x="time_ms", hue="tool", ax=ax)

    x_max = np.percentile(s["time_ms"], clip_percentile)
    x_min = s["time_ms"].min()
    ax.set_xlim(left=x_min * 0.9, right=x_max * 1.1)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Proportion")
    title = f"ECDF ({workload} | {scenario} | {card})"

    if not _ExportConfig.enabled:
        ax.set_title(title)

    if fig is not None:
        fig.tight_layout()
        _save(fig, title=title)
    return ax

# --------------------------------------------------------------------------- #
# Viz 2 / Viz 3 -- deviation scatter, generic + two thin wrappers
# --------------------------------------------------------------------------- #


# Global mapping for presentation-ready axis and legend labels
DISPLAY_LABELS = {
    "median_base": "Kernel Median Time (ms)",
    "mean_base": "Kernel Mean Time (ms)",
    "nb_subkernels": "Kernel Count",
    "scenario": "Scenario",
    "workload": "Workload",
    "card": "GPU Architecture",
    "target_tool": "Reference Tool",
    "metric": "Deviation Metric"
}


def get_label(col_name: str) -> str:
    """Helper to fetch clean presentation labels."""
    if not col_name:
        return ""
    return DISPLAY_LABELS.get(col_name, col_name.replace("_", " ").title())


def plot_deviation_scatter(
    dev_df: pd.DataFrame,
    metric_type: str = "rel",
    metrics: Sequence[str] = METRIC_COLUMNS,
    x: str = "median_base",
    color_by: Optional[str] = "scenario",
    shape_by: Optional[str] = "metric",
    facet_by: Optional[str] = None,
    interactive: bool = False,
    title: Optional[str] = None,
    height: float = 5.0,
    aspect: float = 1.3,
):
    """Generic Baseliner-vs-target deviation scatter.

    x-axis: `x` (default: Baseliner's median execution time for the workload)
    y-axis: the chosen metric's difference (Baseliner - target), abs or rel

    Aesthetics (color_by, shape_by, facet_by) are freely mappable to any column
    in `dev_df` or the generated 'metric' column.
    """
    if dev_df.empty:
        logger.warning("Empty deviation dataframe, nothing to plot.")
        return None
    if metric_type not in ("rel", "abs"):
        raise ValueError("metric_type must be 'rel' or 'abs'")

    _require_single_card(dev_df)

    value_cols = [f"diff_{m}_{metric_type}" for m in metrics]
    id_vars = [c for c in dev_df.columns if c not in value_cols]

    melted = dev_df.melt(id_vars=id_vars, value_vars=value_cols,
                         var_name="metric", value_name="difference")

    melted["metric"] = (
        melted["metric"].str.replace(f"_{metric_type}", "", regex=False)
        .str.replace("diff_", "", regex=False)
        .map(METRIC_LABELS)
    )

    target = dev_df["target_tool"].iloc[0] if "target_tool" in dev_df.columns else "target"
    card_name = dev_df["card"].iloc[0] if "card" in dev_df.columns else None

    y_label = f"Difference {'(%)' if metric_type == 'rel' else '(ms)'} ({target} - {BASELINE_TOOL})"
    x_label = get_label(x)
    base_title = title or f"Deviation: {BASELINE_TOOL} vs {target} ({metric_type.upper()})"
    plot_title = f"{base_title} — {card_name}" if card_name else base_title

    rename_dict = {
        col: get_label(col) for col in [color_by, shape_by, facet_by] if col and col in melted.columns
    }
    plot_df = melted.rename(columns=rename_dict)

    c_col = get_label(color_by) if color_by else None
    s_col = get_label(shape_by) if shape_by else None
    f_col = get_label(facet_by) if facet_by else None

    if interactive:
        fig = px.scatter(
            plot_df,
            x=x,
            y="difference",
            color=c_col,
            symbol=s_col,
            facet_col=f_col,
            hover_data=[c for c in ["workload", "card",
                                    "timestamp_run"] if c in plot_df.columns],
            title=plot_title,
            labels={"difference": y_label, x: x_label},
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.show()
        _save(fig, title=plot_title)
        return fig

    g = sns.relplot(
        data=plot_df,
        x=x,
        y="difference",
        hue=c_col,
        style=s_col,
        col=f_col,
        kind="scatter",
        alpha=0.75,
        height=height,
        aspect=aspect,
    )

    for ax_ in g.axes.flat:
        ax_.axhline(0, color="grey", ls="--", lw=1)
        ax_.set_xlabel(x_label)
        ax_.set_ylabel(y_label)

    if not _ExportConfig.enabled:
        g.figure.suptitle(plot_title, y=1.03)
    _save(g.figure, title=plot_title)
    return g
    return g


def plot_viz2_scenario_comparison(dev_df: pd.DataFrame, metric_type: str = "rel", **kwargs):
    """Viz 2a: Compares B1 vs B2 scenarios using 1-Wasserstein distance.
    X-axis: Median Base Time
    Color: Scenario (B1 vs B2)
    Metric: Wasserstein only (default)
    """
    target = dev_df["target_tool"].iloc[0] if "target_tool" in dev_df.columns and not dev_df.empty else "target"
    kwargs.setdefault("metrics", ["wasserstein"])
    kwargs.setdefault("color_by", "scenario")
    kwargs.setdefault("shape_by", None)
    kwargs.setdefault("facet_by", None)
    kwargs.setdefault(
        "title", f"Deviation vs {target} by Scenario (Wasserstein, {metric_type.upper()})")
    return plot_deviation_scatter(dev_df, metric_type=metric_type, **kwargs)


def plot_viz2_metric_comparison(dev_df: pd.DataFrame, metric_type: str = "rel", **kwargs):
    """Viz 2b: Compares how Median, Mean, and Wasserstein agree/disagree.
    X-axis: Median Base Time
    Color: Metric (Median, Mean, Wasserstein)
    Shape: Metric (optional, tied to color for accessibility)
    Scenarios are mixed together indistinguishably.
    """
    target = dev_df["target_tool"].iloc[0] if "target_tool" in dev_df.columns and not dev_df.empty else "target"
    kwargs.setdefault("metrics", ["median", "mean", "wasserstein"])
    kwargs.setdefault("color_by", "metric")
    kwargs.setdefault("shape_by", None)
    kwargs.setdefault("facet_by", None)
    kwargs.setdefault(
        "title", f"Deviation vs {target} - Comparison Across Metrics ({metric_type.upper()})")
    return plot_deviation_scatter(dev_df, metric_type=metric_type, **kwargs)


def plot_viz3_kernel_count(dev_df: pd.DataFrame, metric_type: str = "rel", **kwargs):
    """Viz 3: Examines if deviation scales with the number of kernel launches.
    X-axis: Median Base Time
    Color: Kernel Count (nb_subkernels) - mapped as a continuous gradient
    Metric: Wasserstein only
    """
    target = dev_df["target_tool"].iloc[0] if "target_tool" in dev_df.columns and not dev_df.empty else "target"
    kwargs.setdefault("metrics", ["wasserstein"])
    kwargs.setdefault("color_by", "nb_subkernels")
    kwargs.setdefault("shape_by", None)
    kwargs.setdefault("facet_by", None)
    kwargs.setdefault(
        "title", f"Deviation vs {target} by Kernel Count (Wasserstein, {metric_type.upper()})")
    return plot_deviation_scatter(dev_df, metric_type=metric_type, **kwargs)

# --------------------------------------------------------------------------- #
# Viz 4 -- coarse-grained stability across the 5 repetitions
# --------------------------------------------------------------------------- #


def plot_viz4_stability(
    dev_df: pd.DataFrame,
    card: str,
    metric_type: str = "rel",
    metrics: Sequence[str] = METRIC_COLUMNS,
    show_outliers: bool = False,
):
    """Viz 4: stability across repetitions for a single `card`, always
    faceted by target_tool (rows) and scenario (columns) -- one box per
    metric x timestamp_run within each facet.
    """
    df = dev_df[dev_df["card"] == card]
    if df.empty:
        logger.warning("No rows for card=%r", card)
        return None

    value_cols = [f"diff_{m}_{metric_type}" for m in metrics]
    id_vars = [c for c in df.columns if c not in value_cols]

    melted = df.melt(
        id_vars=id_vars,
        value_vars=value_cols,
        var_name="metric",
        value_name="difference",
    )
    melted["metric"] = (
        melted["metric"]
        .str.replace(f"_{metric_type}", "", regex=False)
        .str.replace("diff_", "", regex=False)
        .map(METRIC_LABELS)
    )

    y_label = (
        f"Difference {'(%)' if metric_type == 'rel' else '(ms)'} "
        f"({BASELINE_TOOL} - target)"
    )
    target = melted["target_tool"].iloc[0] if "target_tool" in melted.columns else "target"

    g = sns.catplot(
        data=melted,
        kind="box",
        x="metric",
        y="difference",
        hue="timestamp_run",
        row="target_tool",
        col="scenario",
        showfliers=show_outliers,
        height=5,
        aspect=1.0,
    )

    for ax_ in g.axes.flat:
        ax_.axhline(0, color="grey", ls="--")
        ax_.set_xlabel("")
        ax_.set_ylabel(y_label)

    g.set_titles("{col_name}")
    g.legend.set_title("Repetition")
    sns.move_legend(
        g, loc="center left", bbox_to_anchor=(0.95, 0.5),
        title="Repetition", frameon=False,
    )

    title = f"Stability across repetitions ({BASELINE_TOOL} vs {target}, {card}, {metric_type})"
    if not _ExportConfig.enabled:
        g.figure.suptitle(title, y=1.02)

    g.figure.tight_layout(rect=[0, 0, 0.93, 1])
    _save(g.figure, title=title, extra_artists=(g.legend,))
    return g
# --------------------------------------------------------------------------- #
# Viz 5 -- wall time
# --------------------------------------------------------------------------- #


def table_viz5_wall_time(
    exec_df: pd.DataFrame,
    card: str,
) -> None:
    """Viz 5: prints a Markdown table of mean + IQR of `wall_time_s` per
    tool x scenario, for a single card (RQ5). Text-only, not a figure --
    unaffected by export mode."""
    df = exec_df[exec_df["card"] == card]
    if df.empty:
        logger.warning("No rows for card=%r", card)
        return

    def iqr(s: pd.Series) -> float:
        return s.quantile(0.75) - s.quantile(0.25)

    stats = (
        df.groupby(["scenario", "tool"])["wall_time_s"]
        .agg(mean="mean", q1=lambda s: s.quantile(0.25),
             q3=lambda s: s.quantile(0.75), iqr=iqr, n="count")
        .round(2)
        .reset_index()
    )

    stats["mean_iqr"] = stats.apply(
        lambda r: f"{r['mean']:.2f} ({r['iqr']:.2f})", axis=1
    )

    pivot = stats.pivot(index="tool", columns="scenario", values="mean_iqr")
    pivot = pivot.sort_index(axis=1)

    print(f"\n### Viz 5: Wall Time per Tool and Scenario ({card})\n")
    print(pivot.to_markdown())
