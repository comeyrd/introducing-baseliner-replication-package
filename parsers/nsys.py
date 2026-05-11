"""Parse nsys cuda_kern_exec_trace CSV into its own Execution/Run/Sample records.

How it works:
  1. The inner tool (e.g. minimal) parses its own JSON output. We keep that.
  2. We read every kernel launch from the nsys CSV, in launch order.
  3. For each workload, we figure out how many kernels make up ONE repetition
     (the "period"), then read `reps * period` kernels and sum each rep's
     durations to get one time per rep.
  4. We build a parallel Execution with those nsys-measured times so it can be
     compared workload-for-workload against the inner tool's measurements.

Returns: [inner_execution, nsys_execution]
"""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path
from typing import Optional

from .context import ParseContext, ParsedExecution
from .host_info import autofill_card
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
    """Return [(kernel_name, duration_ns), ...] in launch order.

    nsys writes rows in launch order, so no sorting is needed.
    """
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
# Pattern detection: how many kernels make up one repetition?
# ============================================================================

def _detect_pattern(launches: list[tuple[str, float]], cursor: int) -> list[str]:
    """Read kernel names starting at `cursor` until we see one we've seen before.

    The kernels read so far (excluding the repeat) make up exactly one rep.
    For example, [gemm, splitKreduce, gemm, ...] returns [gemm, splitKreduce].
    """
    pattern: list[str] = []
    seen: set[str] = set()
    i = cursor
    while i < len(launches):
        name = launches[i][0]
        if name in seen:
            return pattern
        seen.add(name)
        pattern.append(name)
        i += 1
    return pattern  # ran out of launches


# ============================================================================
# Building the nsys execution
# ============================================================================

def _build_nsys_execution(
    inner: ParsedExecution,
    launches: list[tuple[str, float]],
    ctx: ParseContext,
    csv_path: Path,
) -> list[ParsedExecution]:
    """Walk the inner runs in order; for each one, slice the matching launches
    out of the CSV and turn them into a parallel Run + per-rep Samples."""
    nsys_execution_id = new_id()
    nsys_runs: list[Run] = []
    nsys_samples: list[Sample] = []

    cursor = 0
    for inner_run in inner.runs:
        reps = inner_run.nb_runs or 0

        # 1. Figure out how many kernels make up one rep.
        pattern = _detect_pattern(launches, cursor)
        period = len(pattern)
        consumed = reps * period

        # 2. Take the slice that belongs to this workload, advance cursor.
        slice_ = launches[cursor : cursor + consumed]
        cursor += consumed

        # 3. One time per rep = sum of the `period` kernel durations in that rep.
        per_rep_ms = [
            sum(dur for _, dur in slice_[r * period : (r + 1) * period]) / 1e6
            for r in range(reps)
        ]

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
            nb_runs=len(per_rep_ms),
            gpu_time_s=sum(per_rep_ms) / 1000.0 if per_rep_ms else None,
            has_per_sample=len(per_rep_ms) > 0,
            wraps_run_id=inner_run.run_id,
            raw_config={
                "kernel_pattern": pattern,
                "period": period,
                "main_kernel": pattern[0] if pattern else None,
            },
        ))

    if cursor != len(launches):
        leftover = len(launches) - cursor
        print(f"[parse_nsys] {leftover} launch(es) left over after consuming all workloads")

    # Build the Execution wrapper.
    card = autofill_card(Card(name="unknown", vendor="nvidia", short_id="unknown"))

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
    return [ParsedExecution(execution=nsys_execution, runs=nsys_runs, samples=nsys_samples),inner]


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