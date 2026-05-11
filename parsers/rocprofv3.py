"""Parse rocprof kernel trace CSV into its own Execution/Run/Sample records.

Mirror of parse_nsys, with two differences:
  - Column names: Kernel_Name, Start_Timestamp, End_Timestamp.
  - Rows can be out of launch order; we sort by Dispatch_Id to fix that.

Returns: [inner_execution, rocprof_execution]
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


_SUB_PARSERS = {
    "minimal": parse_minimal,
}


# ============================================================================
# Entry point
# ============================================================================

def parse_rocprof(ctx: ParseContext,start_stop:bool=False) -> list[ParsedExecution]:
    sub_tool = ctx.result.sub_tool
    sub_ret = ctx.result.sub_ret
    if sub_tool is None or sub_ret is None:
        raise ValueError("rocprof ParseContext missing sub_tool/sub_ret")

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

    # Step 2: read all kernel launches from the rocprof CSV.
    csv_path = Path(ctx.result.output_file)
    launches = _read_launches(csv_path)
    if not launches:
        print(f"[parse_rocprof] no launches in {csv_path}; returning inner only")
        return inner_parsed_list

    rocprof_parsed_list = [
        execution
    for inner in inner_parsed_list
    for execution in _build_rocprof_execution(inner, launches, ctx, csv_path,start_stop=start_stop)
    ]
    return rocprof_parsed_list


# ============================================================================
# Reading the CSV
# ============================================================================

def _read_launches(csv_path: Path) -> list[tuple[str, float, float]]:
    """Return [(kernel_name, start_ns, end_ns), ...] in launch order.

    rocprof rows can be out of order; we sort by Dispatch_Id to recover
    true launch order.
    """
    if not csv_path.exists():
        print(f"[parse_rocprof] CSV not found: {csv_path}")
        return []

    rows: list[tuple[int, str, float, float]] = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("Kernel_Name") or "").strip().strip('"')
            if not name:
                continue
            try:
                dispatch_id = int(row["Dispatch_Id"])
                start_ns = float(row["Start_Timestamp"])
                end_ns = float(row["End_Timestamp"])
            except (KeyError, ValueError):
                continue
            rows.append((dispatch_id, name, start_ns, end_ns))

    rows.sort(key=lambda r: r[0])
    return [(name, start, end) for _did, name, start, end in rows]

# ============================================================================
# Pattern detection: how many kernels make up one repetition?
# ============================================================================

def _detect_pattern(launches: list[tuple[str, float, float]], cursor: int) -> list[str]:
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
    return pattern
# ============================================================================
# Building the rocprof execution
# ============================================================================

def _build_rocprof_execution(
    inner: ParsedExecution,
    launches: list[tuple[str, float, float]],
    ctx: ParseContext,
    csv_path: Path,start_stop=False,
) -> list[ParsedExecution]:
    """Walk the inner runs in order; for each one, slice the matching launches
    out of the CSV and turn them into a parallel Run + per-rep Samples."""
    rocprof_execution_id = new_id()
    rocprof_runs: list[Run] = []
    rocprof_samples: list[Sample] = []
    tool = "rocprof"
    if start_stop:
        tool ="rocprof-total"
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
        # 3. Total duration
        if start_stop :
            per_rep_ms = [
                (slice_[(r + 1) * period - 1][2] - slice_[r * period][1]) / 1e6
                for r in range(reps)
            ]
        else:
           per_rep_ms = [
                sum(end - start for _, start, end in slice_[r * period : (r + 1) * period]) / 1e6
                for r in range(reps)
            ]

        # 4. Build the Run + Samples.
        run_id = new_id()
        rocprof_samples.extend(
            Sample(run_id=run_id, sample_index=i, batch_index=None, time_ms=t)
            for i, t in enumerate(per_rep_ms)
        )
        rocprof_runs.append(Run(
            run_id=run_id,
            execution_id=rocprof_execution_id,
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
        print(f"[parse_rocprof] {leftover} launch(es) left over after consuming all workloads")

    # Build the Execution wrapper.
    card = autofill_card(Card(name="unknown", vendor="amd", short_id="unknown"))

    rocprof_execution = Execution(
        execution_id=rocprof_execution_id,
        tool=tool,
        tool_version="unknown",
        scenario=ctx.scenario,
        cmd=ctx.result.cmd,
        datetime=datetime.now().isoformat(),
        backend="hip",
        wall_time_s=ctx.result.wall_time,
        raw_config={
            "rocprof_csv": str(csv_path),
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
        extra_file=str(ctx.result.extra_file) if ctx.result.extra_file else "",
    )
    inner.execution.tool = "minimal-inside"
    return [ParsedExecution(execution=rocprof_execution, runs=rocprof_runs, samples=rocprof_samples),inner]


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