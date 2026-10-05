"""Parse baseliner JSON output into normalized Execution/Run/Sample records.

Input shape (abbreviated):
{
  "baseliner_version": "...",
  "datetime": "...",
  "git_version": "...",
  "campaign_runs": [
    {
      "id": ..., "name": ..., "recipe_name": ..., "recipe": {...},
      "benchmark_runs": {
        "cuda": {                          # or "hip"
          "<workload_name>": {
            "plan": {"workload": {"options": {"Workload": {"work_size": {"value": N}}}}},
            "benchmark_report": {
              "hardware": {"card_name": "..."},
              "results": [{"measurements": [{"name": "...", "data": ...}, ...]}]
            }
          }
        }
      }
    }
  ]
}

One file → one or more ParsedExecution (one per campaign_run).
"""
from __future__ import annotations
import numpy as np
import json
from typing import Any

from .context import ParseContext, ParsedExecution
from .host_info import autofill_card,set_active_card
from .id import new_id
from .schema import Card, Execution, Run, Sample, Vendor
def parse_baseliner(ctx: ParseContext) -> list[ParsedExecution]:
    with ctx.result.output_file.open() as f:
        data = json.load(f)

    tool_version = data.get("baseliner_version", "unknown")

    std_out=str(ctx.result.std_out_file)
    std_err=str(ctx.result.std_err_file)
    primary_file=str(ctx.result.output_file)

    wall_time_s = ctx.result.wall_time
    parsed_executions: list[ParsedExecution] = []

    for campaign in data.get("campaign_runs", []):
        execution_id = new_id()
        runs: list[Run] = []
        samples: list[Sample] = []
        backend = "cuda"

        for backend_name, workloads in campaign.get("benchmark_runs", {}).items():
            if backend_name not in ("cuda", "hip"):
                print("bad backend")
                continue
            backend = backend_name

            for workload_name, entry in workloads.items():
                ## every workload
                plan = entry["plan"]
                for result in entry["benchmark_report"]["results"]:
                    #every axe
                    new_run = Run()
                    measurements = {m["name"]: m["data"] for m in result["measurements"]}
                    new_run.run_id = result["id"]
                    new_run.execution_id = execution_id
                    new_run.workload = workload_name
                    if result["sweep_point"] == {}:
                        new_run.work_size = plan["workload"]["options"]["Workload"]["work_size"]["value"]
                    else:
                        new_run.work_size = int(result["sweep_point"]["Workload"]["work_size"]["value"])
                    new_run.mean_ms = measurements.get("mean")
                    new_run.median_ms = measurements.get("median")
                    new_run.noise_pct = measurements.get("coefficient_of_variation")
                    new_run.nb_runs = measurements.get("repetitions")
                    new_run.gpu_time_s =  np.sum(measurements.get("execution_time_vector",[])) / 1000 
                    new_run.cpu_time_s = measurements.get("cpu_time") / 1000
                    new_run.memory_bandwidth_gbs = measurements.get("memory_bandwidth")
                    new_run.arithmetic_bandwidth_gflops = measurements.get("arithmetic_bandwidth")
                    new_run.setup_host_ms = measurements.get("host_setup_time")
                    new_run.setup_device_ms = measurements.get("device_setup_time")
                    new_run.warmup_ms = measurements.get("warmup_time")
                    new_run.fetch_result_ms = measurements.get("fetch_results_time")
                    new_run.raw_config = plan
                    
                    # Samples: one per execution_time_vector entry, with batch_index from batch_size_vector.
                    exec_times = measurements.get("execution_time_vector") or []
                    batch_sizes = measurements.get("batch_size_vector") or []
                    batch_index_for_sample: list[int | None] = []
                    for batch_idx, size in enumerate(batch_sizes):
                        batch_index_for_sample.extend([batch_idx] * int(size))
                    while len(batch_index_for_sample) < len(exec_times):
                        batch_index_for_sample.append(None)

                    run_samples = [
                        Sample(
                            run_id=new_run.run_id,
                            sample_index=i,
                            batch_index=batch_index_for_sample[i],
                            time_ms=float(t),
                        )
                        for i, t in enumerate(exec_times)
                    ]
                    new_run.has_per_sample = len(run_samples) > 0

                    runs.append(new_run)
                    samples.extend(run_samples)

        card_name = _first_card_name(campaign)
        card = autofill_card(Card(
            name=card_name,
            vendor=_vendor_from_name(card_name),
            short_id=_short_id_from_name(card_name),
        ))
        set_active_card(card)
        execution = Execution(
            execution_id=execution_id,
            tool="baseliner",
            tool_version=tool_version,
            scenario = ctx.scenario,
            cmd=ctx.result.cmd,
            datetime=data.get("datetime"),
            backend=backend,
            wall_time_s=wall_time_s,
            raw_config={
                "baseliner_id":  data.get("id"),
                "git_version":   data.get("git_version"),
                "datetime":      data.get("datetime"),
                "campaign_id":   campaign.get("id"),
                "campaign_name": campaign.get("name"),
                "recipe_name":   campaign.get("recipe_name"),
                "recipe":        campaign.get("recipe"),
                "wall_seconds":  ctx.result.wall_time,
            },
            host=ctx.host,
            card=card,
            std_out=std_out,
            std_err=std_err,
            primary_file=primary_file
        )

        parsed_executions.append(ParsedExecution(execution=execution, runs=runs, samples=samples))

    return parsed_executions



def _first_card_name(campaign: dict[str, Any]) -> str:#
    """Card name lives inside each workload's hardware block; grab the first one."""
    for workloads in campaign.get("benchmark_runs", {}).values():
        for entry in workloads.values():
            return entry["benchmark_report"]["hardware"]["card_name"]
    return "unknown"


def _vendor_from_name(name: str) -> Vendor:
    lowered = name.lower()
    if any(k in lowered for k in ("tesla", "nvidia", "geforce", "quadro")):
        return "nvidia"
    return "amd"


def _short_id_from_name(name: str) -> str:
    """Cheap heuristic: 'Tesla V100' → 'v100', 'AMD MI210' → 'mi210'."""
    for token in name.lower().replace("-", " ").replace("_", " ").split():
        if any(c.isdigit() for c in token):
            return token
    return name.lower().split()[0] if name else "unknown"