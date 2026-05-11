import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import pandas as pd
import numpy as np

def plot_execution_metrics_grouped(
    executions: pd.DataFrame,
    metrics: list[str],
    log: bool = False,
    title: str = "",
):
    df = executions.copy()
    df["group"] = df["tool"] + " · " + df["scenario"]

    long = df.melt(
        id_vars=["group", "execution_id"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )

    g = sns.catplot(
        data=long, kind="bar",
        x="group", y="value", hue="metric",
        height=5, aspect=2,
    )
    g.set_xticklabels(rotation=30, ha="right")
    if log:
        g.set(yscale="log")
    if title:
        g.fig.suptitle(title, y=1.02)
    return g
  

def plot_run_metrics(runs, x="workload",y="mean_ms",hue=None ,ax=None, log=False, title=""):
    """Bar plot: x=x, y=y, hue=execution_id. Filter `runs` before calling."""
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    if hue is not None:
        sns.barplot(data=runs, x=x, y=y, ax=ax, hue=hue)
        if hue == "execution_id" and "execution_name" in runs.columns:
            id_to_name = dict(zip(runs["execution_id"], runs["execution_name"]))
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, [id_to_name.get(l, l) for l in labels])
    else:
        sns.barplot(data=runs, x=x, y=y, ax=ax)
    if ax is None:
        ax = plt.gca()
    if log:
        ax.set_yscale("log")
    ax.set_title(title or y)
    ax.tick_params(axis="x", rotation=30)
    if fig is not None:
        fig.tight_layout()
    return ax


def plot_run_metric_filtered(runs,y,x="workload",work_size=256,execution_id=None,ax=None,log=False):
    data = runs.copy()
    if len(data["work_size"].unique())>1:
        data = data[(data["work_size"]==work_size) ]
    if execution_id is not None:
        data = data[data["execution_id"]==execution_id]
    hue = None
    if execution_id is None:
        hue = "execution_id"
    plot_run_metrics(data,x=x,y=y,ax=ax,log=log,hue=hue,title=f"comparing : {y} with work_size {work_size}")


def plot_run_metric_row(runs,x,y,work_size=256,log=False):
    execution_ids = runs["execution_id"].unique()
    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(execution_ids),
        figsize=(5 * len(execution_ids), 4),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    
    for i, exec_id in enumerate(execution_ids):
        plot_run_metric_filtered(runs,x=x,y=y,work_size=work_size,execution_id=exec_id,ax=axes[0,i],log=log)
    fig.tight_layout()
    

def full_length_plot(runs,x="workload",y="mean_ms"):
  execution_ids = runs["execution_id"].unique()
  work_sizes = sorted(runs["work_size"].unique())

  fig, axes = plt.subplots(
      nrows=len(execution_ids),
      ncols=len(work_sizes),
      figsize=(5 * len(work_sizes), 4 * len(execution_ids)),
      squeeze=False,
      sharex=True,
      sharey=True,
  )

  for i, exec_id in enumerate(execution_ids):
      for j, ws in enumerate(work_sizes):
          sub_df = runs[(runs["execution_id"] == exec_id) & (runs["work_size"] == ws)]
          plot_run_metrics(
              sub_df, x,y, ax=axes[i, j],
              title=f"{exec_id} · ws={ws}",log=True
          )

  fig.tight_layout()
  
  
def process_results(result_path= "dataset/host1/A/",type="A"):
  executions = pd.read_csv(result_path+"executions.csv")
  runs = pd.read_csv(result_path+"runs.csv")
  samples = pd.read_csv(result_path+"samples.csv")
  name_map = (executions["tool"] + " " + executions["scenario"]).to_dict()
  name_map = dict(zip(executions["execution_id"], executions["tool"] + " " + executions["scenario"]))

  runs["execution_name"] = runs["execution_id"].map(name_map)

  plot_execution_metrics_grouped(executions,["total_workload_time_s","total_gpu_time_s","total_cpu_time_s","wall_time_s"])
  plot_execution_metrics_grouped(executions,["ms_overhead_per_kernel"])
  if type == "A":
    plot_run_metric_filtered(runs,y="mean_ms")
    plot_run_metric_filtered(runs,y="median_ms")
  if type == "B":
    plot_run_metric_filtered(runs,y="mean_ms",work_size=10)
    plot_run_metric_filtered(runs,y="median_ms",work_size=10)
    plot_run_metric_filtered(runs,y="mean_ms",work_size=50)
    plot_run_metric_filtered(runs,y="median_ms",work_size=50)
  return executions,runs,samples
    