"""Parse a simple benchmark JSON output into normalized Execution/Run/Sample records.

Input shape: a flat JSON list, one entry per workload:
[
  {
    "name": "Gemmc_3m",
    "count": 50,
    "mean_ms": 0.613335,
    "median_ms": 0.04608,
    "min_ms": 0.04608,
    "max_ms": 28.3525,
    "stddev_ms": 4.00297,
    "noise_pct": 652.657,
    "samples_ms": [28.3525, 0.080896, ...]
  },
  ...
]

One file -> one ParsedExecution. Each list entry -> one Run + N Samples.
"""
from __future__ import annotations
import json
import re
from typing import Any
from datetime import datetime
from .context import ParseContext, ParsedExecution
from .host_info import autofill_card
from .id import new_id
from .schema import Card, Execution, Run, Sample

_SETUP_RE = re.compile(r"Setup:.*?\|\s*(\d+)\s*work_size", re.IGNORECASE)


def parse_minimal(ctx: ParseContext) -> list[ParsedExecution]:
    with ctx.result.output_file.open() as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected top-level JSON array, got {type(data).__name__}"
        )

    std_out = str(ctx.result.std_out_file)
    std_err = str(ctx.result.std_err_file)
    primary_file = str(ctx.result.output_file)
    wall_time_s = ctx.result.wall_time
    work_size = _read_work_size(ctx.result.std_out_file)
    execution_id = new_id()
    runs: list[Run] = []
    samples: list[Sample] = []

    for entry in data:
        run = _parse_entry(entry, execution_id,work_size)
        run_samples = _build_samples(run.run_id, entry.get("samples_ms") or [])
        run.has_per_sample = len(run_samples) > 0

        runs.append(run)
        samples.extend(run_samples)

    # No card/host info in this format; fill what we can from context.
    card = autofill_card(Card(
        name="unknown",
        vendor="nvidia",
        short_id="unknown",
    ))

    execution = Execution(
        execution_id=execution_id,
        tool="minimal",
        tool_version="unknown",
        scenario=ctx.scenario,
        cmd=str(ctx.result.cmd),
        datetime=str(datetime.now().isoformat()),
        backend="cuda",
        wall_time_s=wall_time_s,
        raw_config={
            "source_file": primary_file,
            "wall_seconds": wall_time_s,
            "n_workloads": len(data),
        },
        host=ctx.host,
        card=card,
        std_out=std_out,
        std_err=std_err,
        primary_file=primary_file,
    )

    return [ParsedExecution(execution=execution, runs=runs, samples=samples)]


def _parse_entry(entry: dict[str, Any], execution_id: str,work_size:int) -> Run:
    """Map one JSON entry to a Run record."""
    run = Run()
    run.run_id = new_id()
    run.execution_id = execution_id
    run.workload = entry["name"]
    run.work_size = work_size

    run.mean_ms = entry.get("mean_ms")
    run.median_ms = entry.get("median_ms")
    run.noise_pct = entry.get("noise_pct")
    run.nb_runs = entry.get("count")

    # Derive total GPU time from the per-sample vector (in ms -> s).
    samples_ms = entry.get("samples_ms") or []
    run.gpu_time_s = sum(samples_ms) / 1000.0 if samples_ms else None

    # Fields not present in this format -> leave unset / None.
    run.cpu_time_s = None
    run.memory_bandwidth_gbs = None
    run.arithmetic_bandwidth_gflops = None
    run.setup_host_ms = None
    run.setup_device_ms = None
    run.warmup_ms = None
    run.fetch_result_ms = None

    # Keep the original entry around (minus the bulky samples list) for traceability.
    run.raw_config = {k: v for k, v in entry.items() if k != "samples_ms"}

    return run


def _build_samples(run_id: str, samples_ms: list[float]) -> list[Sample]:
    """One Sample per entry in samples_ms. No batch info in this format."""
    return [
        Sample(
            run_id=run_id,
            sample_index=i,
            batch_index=None,
            time_ms=float(t),
        )
        for i, t in enumerate(samples_ms)
    ]
    
def _read_work_size(stdout_path) -> int | None:
    """Best-effort scan of stdout for the Setup line."""
    if stdout_path is None:
        return None
    try:
        with open(stdout_path, "r", errors="replace") as f:
            for line in f:
                m = _SETUP_RE.search(line)
                if m:
                    return int(m.group(1))
    except (OSError, FileNotFoundError):
        return None
    return None