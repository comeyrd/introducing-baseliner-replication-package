"""Parse nsys cuda_kern_exec_trace CSV into its own Execution/Run/Sample records.

How it works:
  1. The inner tool (e.g. minimal) parses its own JSON output. We keep that.
  2. We read every kernel launch from the nsys CSV, in launch order.
  3. For each workload, we dynamically scan forward to find the exact N-kernel 
     pattern that repeats `reps` times. This bypasses any cuBLAS/tuning setup.
  4. Any setup/tuning kernels found *before* the loop are summed into the first rep.
  5. We build a parallel Execution with those nsys-measured times.

Returns: [inner_execution, nsys_execution]
"""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path
from typing import Optional

from .context import ParseContext, ParsedExecution
from .host_info import get_active_card
from .id import new_id
from .minimal import parse_minimal
from .schema import Card, Execution, Run, Sample, Wraps


# Map sub_tool name -> parser function.
_SUB_PARSERS = {
    "minimal": parse_minimal,
}

# ============================================================================
# Entry point
# ============================================================================

def parse_nsys(ctx: ParseContext) -> list[ParsedExecution]:
    sub_tool = ctx.result.sub_tool
    sub_ret = ctx.result.sub_ret
    if sub_tool is None or sub_ret is None:
        raise ValueError("nsys ParseContext missing sub_tool/sub_ret")

    inner_parser = _SUB_PARSERS.get(sub_tool)
    if inner_parser is None:
        raise ValueError(f"No parser registered for sub_tool={sub_tool!r}")

    # Step 1: run the inner parser on the inner tool's own output.
    sub_ret.std_out_file = ctx.result.std_out_file
    inner_ctx = ParseContext(
        result=sub_ret,
        host=ctx.host,
        scenario=ctx.scenario,
        repo_path=ctx.repo_path,
        wraps=ctx.wraps,
    )
    inner_parsed_list = inner_parser(inner_ctx)

    # Step 2: read all kernel launches from the nsys CSV.
    csv_path = Path(ctx.result.output_file)
    launches = _read_launches(csv_path)
    if not launches:
        print(f"[parse_nsys] no launches in {csv_path}; returning inner only")
        return inner_parsed_list

    # Step 3: build a parallel nsys execution for each inner execution.
    nsys_parsed_list = [
        execution
    for inner in inner_parsed_list
    for execution in _build_nsys_execution(inner, launches, ctx, csv_path)
    ]

    return nsys_parsed_list

# ============================================================================
# Reading the CSV
# ============================================================================

def _read_launches(csv_path: Path) -> list[tuple[str, float]]:
    """Return [(kernel_name, duration_ns), ...] in launch order."""
    if not csv_path.exists():
        print(f"[parse_nsys] CSV not found: {csv_path}")
        return []

    launches: list[tuple[str, float]] = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("Kernel Name") or "").strip()
            if not name:
                continue
            try:
                duration_ns = float(row["Kernel Dur (ns)"])
            except (KeyError, ValueError):
                continue
            launches.append((name, duration_ns))
    return launches

# ============================================================================
# Pattern detection: finding the exact loop window
# ============================================================================

def _find_next_workload(launches: list[tuple[str, float]], start_cursor: int, reps: int):
    """
    Scans forward to find the start of the repeating benchmark loop.
    Returns (loop_start_index, pattern).
    """
    max_period = 20

    for i in range(start_cursor, len(launches) - reps + 1):
        for p in range(1, max_period + 1):
            if i + p * reps > len(launches):
                continue

            pattern = [launches[i + k][0] for k in range(p)]

            is_match = True
            for r in range(1, reps):
                for k in range(p):
                    if launches[i + r * p + k][0] != pattern[k]:
                        is_match = False
                        break
                if not is_match:
                    break

            if is_match:
                return i, pattern

    return None, None

# ============================================================================
# Building the nsys execution
# ============================================================================

def _build_nsys_execution(
    inner: ParsedExecution,
    launches: list[tuple[str, float]],
    ctx: ParseContext,
    csv_path: Path,
) -> list[ParsedExecution]:
    nsys_execution_id = new_id()
    nsys_runs: list[Run] = []
    nsys_samples: list[Sample] = []

    cursor = 0
    for inner_run in inner.runs:
        reps = inner_run.nb_runs or 0
        if reps <= 0:
            continue

        # 1. Find the exact start of the timed loop
        loop_start_idx, pattern = _find_next_workload(launches, cursor, reps)

        if loop_start_idx is None:
            print(f"\n[parse_nsys] ERROR: Could not find {reps} repeating iterations for workload '{inner_run.workload}'!")
            print(f"[parse_nsys] -> The trace might be truncated, or the pattern is too noisy. Skipping this workload.\n")
            continue

        period = len(pattern)

        # 2. Extract the setup/tuning kernels that occurred before the loop started
        slice_setup = launches[cursor : loop_start_idx]
        
        # Extract the benchmark loop kernels
        loop_end_idx = loop_start_idx + reps * period
        slice_loop = launches[loop_start_idx : loop_end_idx]

        # 3. Calculate per-rep durations (adding setup kernels to the 0th rep)
        per_rep_ms = []
        for r in range(reps):
            duration_ns = sum(dur for _, dur in slice_loop[r * period : (r + 1) * period])
            # Add the duration of all tuning/setup kernels to the first rep
            if r == 0:
                duration_ns += sum(dur for _, dur in slice_setup)
            per_rep_ms.append(duration_ns / 1e6)

        # Update cursor to the end of this workload's loop
        cursor = loop_end_idx

        # 4. Build the Run + Samples.
        run_id = new_id()
        nsys_samples.extend(
            Sample(run_id=run_id, sample_index=i, batch_index=None, time_ms=t)
            for i, t in enumerate(per_rep_ms)
        )
        nsys_runs.append(Run(
            run_id=run_id,
            execution_id=nsys_execution_id,
            workload=inner_run.workload,
            work_size=inner_run.work_size,
            mean_ms=_mean(per_rep_ms),
            median_ms=_median(per_rep_ms),
            nb_subkernels=period,
            nb_runs=len(per_rep_ms),
            gpu_time_s=sum(per_rep_ms) / 1000.0 if per_rep_ms else None,
            has_per_sample=len(per_rep_ms) > 0,
            wraps_run_id=inner_run.run_id,
            raw_config={
                "kernel_pattern": pattern,
                "period": period,
                "main_kernel": pattern[0] if pattern else None,
                "setup_kernels_count": len(slice_setup)
            },
        ))

    # Log any kernels that were ignored at the very end of the file
    if cursor != len(launches):
        leftover = len(launches) - cursor
        print(f"\n[parse_nsys] WARNING: {leftover} kernels left over at the end of the trace!")
        print(f"[parse_nsys] -> These kernels were not consumed by any workload. First few left over: {[k[0] for k in launches[cursor:cursor+3]]}\n")

    card = get_active_card()

    nsys_execution = Execution(
        execution_id=nsys_execution_id,
        tool="nsys",
        tool_version="unknown",
        scenario=ctx.scenario,
        cmd=ctx.result.cmd,
        datetime=datetime.now().isoformat(),
        backend="cuda",
        wall_time_s=ctx.result.wall_time,
        raw_config={
            "nsys_csv": str(csv_path),
            "nsys_rep": str(ctx.result.extra_file) if ctx.result.extra_file else None,
            "n_launches": len(launches),
        },
        host=ctx.host,
        card=card,
        wraps=Wraps(
            tool=inner.execution.tool,
            tool_version=inner.execution.tool_version,
            execution_id=inner.execution.execution_id,
        ),
        std_out=str(ctx.result.std_out_file),
        std_err=str(ctx.result.std_err_file),
        primary_file=str(ctx.result.output_file),
        extra_file=str(ctx.result.extra_file) if ctx.result.extra_file else None,
    )
    inner.execution.tool = "minimal-inside"
    return [ParsedExecution(execution=nsys_execution, runs=nsys_runs, samples=nsys_samples), inner]

# ============================================================================
# Tiny helpers
# ============================================================================

def _mean(xs: list[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None

def _median(xs: list[float]) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2

