import pandas as pd

def process_experiment(experiment):
  executions = pd.read_json(experiment["executions"], lines=True)
  runs = pd.read_json(experiment["runs"], lines=True)
  samples = pd.read_json(experiment["samples"], lines=True)
  #Summing infos
  runs["workload_time_s"] = runs["gpu_time_s"] + ((runs["setup_host_ms"]+runs["setup_device_ms"]+runs["warmup_ms"]+runs["fetch_result_ms"])/1000)
  runs["granular_overhead_pct"] = 100*runs["cpu_time_s"]/runs["workload_time_s"]
  runs["total_overhead_pct"] = 100*runs["cpu_time_s"]/(runs["gpu_time_s"])
  runs["granular_overhead_per_k_ms"] = 1000*(runs["cpu_time_s"]-runs["workload_time_s"]) / runs["nb_runs"]
  runs["total_overhead_per_k_ms"] = 1000*(runs["cpu_time_s"]-(runs["gpu_time_s"])) / runs["nb_runs"]
  #Propagate to executions
  totals = (
    runs.groupby("execution_id", as_index=False)
        .agg(total_gpu_time_s=("gpu_time_s", "sum"),
             total_cpu_time_s=("cpu_time_s", "sum"),
             total_workload_time_s=("workload_time_s","sum"),
             total_kernel_runs=("nb_runs","sum"))
  )
  executions = executions.merge(totals, on="execution_id", how="left")
  executions["overhead"] = executions["wall_time_s"]/ executions["total_gpu_time_s"]
  executions["ms_overhead_per_kernel"] = ((executions["wall_time_s"] - executions["total_gpu_time_s"])/executions["total_kernel_runs"])*1000
  return runs,executions,samples
  
def process_output(output):
    runs_list = []
    executions_list = []
    samples_list = []

    for experiment in output:
        runs, executions, samples = process_experiment(experiment)
        runs_list.append(runs)
        executions_list.append(executions)
        samples_list.append(samples)

    total_runs = pd.concat(runs_list, ignore_index=True)
    total_executions = pd.concat(executions_list, ignore_index=True)
    total_samples = pd.concat(samples_list, ignore_index=True)
    return total_runs, total_executions, total_samples