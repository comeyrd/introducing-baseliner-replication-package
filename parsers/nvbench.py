"""Parse nvbench JSON output into normalized Execution/Run/Sample records.

Input shape (abbreviated):
{
  "meta": {
    "argv": [...],
    "version": {"nvbench": {"string": "0.1.0", "git_sha": "...", ...}}
  },
  "devices": [
    {"id": 0, "name": "Tesla V100-...", "number_of_sms": 80, "global_memory_size": ..., ...},
    ...
  ],
  "benchmarks": [
    {
      "name": "Gemmc_3m",
      "devices": [2],                              # which device(s) actually ran
      "axes": null,                                # parameterized axes (we assume null for now)
      "states": [
        {
          "name": "Device=2",
          "device": 2,
          "is_skipped": false,                     # can be true!
          "summaries": [
            {"tag": "nv/cold/sample_size",       "data": [{"value": "500"}]},
            {"tag": "nv/cold/time/gpu/mean",     "data": [{"value": "<seconds>"}]},
            {"tag": "nv/cold/time/gpu/min",      ...},
            {"tag": "nv/cold/time/gpu/max",      ...},
            {"tag": "nv/cold/time/gpu/stdev/absolute", ...},
            {"tag": "nv/cold/time/gpu/stdev/relative", ...},  # noise as fraction
            {"tag": "nv/cold/walltime",          ...},
            ...
          ]
        }
      ]
    }
  ]
}
One file → one ParsedExecution. No per-sample data (nvbench only emits summaries).
"""
from __future__ import annotations

from datetime import datetime
import json
from typing import Any, Optional

from .context import ParseContext, ParsedExecution
from .host_info import autofill_card
from .id import new_id
from .schema import Card, Execution, Run

def parse_nvbench(ctx: ParseContext) -> list[ParsedExecution]:
    with ctx.result.output_file.open() as f:
        data = json.load(f)
    execution_id = new_id()
    meta = data.get("meta", {})
    nvbench_version = meta.get("version", {}).get("nvbench", {}).get("string", "unknown")
    wall_time_s = ctx.result.wall_time
    # --- Card: pick the device that was actually benchmarked ---
    device_id = _device_id_used(data)
    device = _find_device(data.get("devices", []), device_id)
    card = autofill_card(_card_from_device(device)) if device else autofill_card(Card(
        name="unknown", vendor="nvidia", short_id="unknown",
    ))

    # --- Runs: one per benchmark.state ---
    runs: list[Run] = []
    for benchmark in data.get("benchmarks", []):
        workload = benchmark["name"]
        for state in benchmark.get("states", []):
            new_run = Run()
            is_skipped = bool(state.get("is_skipped", False))
            if is_skipped:
                continue
            new_run.run_id = new_id()
            new_run.execution_id = execution_id
            new_run.workload = workload
            new_run.raw_config={"benchmark": benchmark, "state_name": state.get("name")},
            new_run.has_per_sample=False
            new_run.wraps_run_id=None

            summaries = {s["tag"]: s for s in state.get("summaries", [])}
            new_run.work_size = int(state.get("axis_values",[])[0]["value"])
            new_run.mean_ms = _value_ms(summaries, "nv/cold/time/gpu/mean")
            new_run.noise_pct = _value_pct(summaries, "nv/cold/time/gpu/stdev/relative")
            new_run.nb_runs = _value_int(summaries, "nv/cold/sample_size")
            new_run.gpu_time_s = _value_float(summaries, "nv/cold/walltime")
            new_run.arithmetic_bandwidth_gflops = _value_gb(summaries,"nv/cold/bw/item_rate")
            new_run.memory_bandwidth_gbs = _value_gb(summaries,"nv/cold/bw/global/bytes_per_second")

            runs.append(new_run)

    execution = Execution(
        execution_id=execution_id,
        tool="nvbench",
        tool_version=nvbench_version,
        scenario=ctx.scenario,
        cmd=ctx.result.cmd,
        backend="cuda",
        datetime=datetime.now().isoformat(),  
        host=ctx.host,
        card=card,
        raw_config={
            "meta": meta,
            "device_id": device_id,
            "wall_seconds": ctx.result.wall_time,
        },
        wraps=ctx.wraps,
        std_out = str(ctx.result.std_out_file),
        std_err= str(ctx.result.std_err_file),
        primary_file=str(ctx.result.output_file),
        extra_file=str(ctx.result.extra_file),
        wall_time_s=wall_time_s
    )

    return [ParsedExecution(execution=execution, runs=runs, samples=[])]


# --- Tool-specific helpers ---

def _device_id_used(data: dict[str, Any]) -> Optional[int]:
    """Pick the device id that benchmarks actually ran on. Falls back to first device."""
    for benchmark in data.get("benchmarks", []):
        devices = benchmark.get("devices") or []
        if devices:
            return int(devices[0])
    devices_list = data.get("devices") or []
    return int(devices_list[0]["id"]) if devices_list else None


def _find_device(devices: list[dict[str, Any]], device_id: Optional[int]) -> Optional[dict[str, Any]]:
    if device_id is None:
        return None
    return next((d for d in devices if int(d.get("id", -1)) == device_id), None)


def _card_from_device(device: dict[str, Any]) -> Card:
    """Build a Card from nvbench's rich device info — most fields come straight from here."""
    name = device.get("name", "unknown")
    sm_version = device.get("sm_version")  # e.g. 700 → "7.0"
    return Card(
        name=name,
        vendor="nvidia",
        short_id=_short_id_from_name(name),
        compute_capability=f"{sm_version // 100}.{(sm_version % 100) // 10}" if sm_version else None,
        sm_count=device.get("number_of_sms"),
        memory_bytes=device.get("global_memory_size"),
    )


def _short_id_from_name(name: str) -> str:
    """'Tesla V100-DGXS-32GB' → 'v100'."""
    for token in name.lower().replace("-", " ").replace("_", " ").split():
        if any(c.isdigit() for c in token):
            return token
    return name.lower().split()[0] if name else "unknown"


def _summary_value(summaries: dict[str, dict[str, Any]], tag: str) -> Optional[str]:
    """Pull the raw string value out of a summary entry, or None if missing."""
    entry = summaries.get(tag)
    if not entry:
        return None
    data = entry.get("data") or []
    if not data:
        return None
    return data[0].get("value")


def _value_float(summaries, tag) -> Optional[float]:
    raw = _summary_value(summaries, tag)
    return float(raw) if raw is not None else None


def _value_ms(summaries, tag) -> Optional[float]:
    """Times in nvbench are seconds; convert to milliseconds."""
    raw = _summary_value(summaries, tag)
    return float(raw) * 1000.0 if raw is not None else None

def _value_gb(summaries, tag) -> Optional[float]:
    """Times in nvbench are seconds; convert to milliseconds."""
    raw = _summary_value(summaries, tag)
    return float(raw) / 1e9 if raw is not None else None



def _value_pct(summaries, tag) -> Optional[float]:
    """nvbench's stdev/relative is a fraction (0.027... = 2.7%); convert to percent."""
    raw = _summary_value(summaries, tag)
    return float(raw) * 100.0 if raw is not None else None


def _value_int(summaries, tag) -> Optional[int]:
    raw = _summary_value(summaries, tag)
    return int(raw) if raw is not None else None
