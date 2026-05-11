import pandas as pd
import os

def _extract_card(raw):
    """card column is stored as a stringified dict; pull short_id out."""
    if isinstance(raw, dict):
        return raw.get("short_id")
    import ast
    try:
        return ast.literal_eval(raw).get("short_id")
    except (ValueError, SyntaxError):
        return None

      
def analysis_per_execution(executions, runs, metric="mean_ms"):
    ex = executions.copy()
    ex["system"] = ex["card"].map(_extract_card)
    ex["protocol"] = ex["scenario"]

    def _pick_known(group):
        known = group[group["system"] != "unknown"]
        if known.empty:
            return None
        baseliner_known = known[known["tool"] == "baseliner"]
        if not baseliner_known.empty:
            return baseliner_known["system"].iloc[0]
        return known["system"].iloc[0]

    known_per_protocol = (
        ex.groupby("protocol", group_keys=False)
        .apply(_pick_known, include_groups=False)
    )
    mask = ex["system"] == "unknown"
    ex.loc[mask, "system"] = ex.loc[mask, "protocol"].map(known_per_protocol)

    meta = ex[["execution_id", "system", "protocol", "tool"]]
    r = runs.merge(meta, on="execution_id", how="left")

    ref_col = f"{metric}_ref"
    dev_col = f"{metric}_abs_dev"

    ref = (
        r[r["tool"] == "baseliner"]
        .groupby(["system", "protocol", "workload", "work_size"], as_index=False)[metric]
        .mean()
        .rename(columns={metric: ref_col})
    )
    r = r.merge(ref, on=["system", "protocol", "workload", "work_size"], how="left")
    r[dev_col] = r[metric] - r[ref_col]

    mean_dev = r.groupby("execution_id")[dev_col].mean().rename(f"{metric}_dev_mean")
    median_dev = r.groupby("execution_id")[dev_col].median().rename(f"{metric}_dev_median")

    is_baseliner = ex.set_index("execution_id")["tool"] == "baseliner"
    mean_dev = mean_dev.where(~is_baseliner.reindex(mean_dev.index))
    median_dev = median_dev.where(~is_baseliner.reindex(median_dev.index))

    ex[f"{metric}_dev_mean"]   = ex["execution_id"].map(mean_dev)   * 1000
    ex[f"{metric}_dev_median"] = ex["execution_id"].map(median_dev) * 1000

    cols = ["execution_id", "system", "protocol", "tool",
            "wall_time_s", f"{metric}_dev_median", f"{metric}_dev_mean"]
    return ex[cols]

def analysis_per_execution_mean(trials, metric="mean_ms"):
    per_exec_frames = []
    for executions, runs in trials:
        per_exec_frames.append(analysis_per_execution(executions, runs, metric=metric))

    combined = pd.concat(per_exec_frames, ignore_index=True)

    return (
        combined.groupby(["system", "protocol", "tool"], as_index=False, dropna=False)
        .agg(
            wall_time_s=("wall_time_s", "mean"),
            median_dev_us=(f"{metric}_dev_median", "mean"),
            mean_dev_us=(f"{metric}_dev_mean", "mean"),
            n_trials=("wall_time_s", "count"),
        )
    )
    
def analysis_on_folder(base="results/final/"):
    trials_by_sub = {}  # {"A": [...], "B": [...]}

    for run_dir in sorted(os.listdir(base)):
        run_path = os.path.join(base, run_dir)
        if not os.path.isdir(run_path):
            continue

        for sub in sorted(os.listdir(run_path)):
            sub_path = os.path.join(run_path, sub)
            if not os.path.isdir(sub_path):
                continue

            runs_csv = os.path.join(sub_path, "runs.csv")
            exec_csv = os.path.join(sub_path, "executions.csv")

            if not (os.path.exists(runs_csv)
                    and os.path.exists(exec_csv)
                    ):
                continue

            print(f"=== {run_dir}/{sub} ===")
            runs = pd.read_csv(runs_csv)
            executions = pd.read_csv(exec_csv)

            trials_by_sub.setdefault(sub, []).append((executions, runs))

    for sub, trials in trials_by_sub.items():
        print(f"\n########## Analysis for sub='{sub}' ({len(trials)} trials) ##########")
        print(analysis_per_execution_mean(trials).to_string())