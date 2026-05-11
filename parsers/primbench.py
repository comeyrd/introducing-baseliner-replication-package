"""Parse primbench JSON output into normalized Execution/Run/Sample records.

Input shape (abbreviated):
{
  "context": {
    "general": {
      "algorithm": "Gemm",
      "library_build_type": "release",
      "gpu":      {"name": "...", "arch": "...", "pci_bus_id": "..."},
      "backend":  {"name": "hip"|"cuda", "driver_version": "...", "runtime_version": "...", ...},
      "host_name": "...",
      "date": "..."
    },
    "settings": {"size": ..., "min_secs": ..., ...},   # all CLI flags + defaults
    "flags":    {"sync": false}
  },
  "specializations": [
    {
      "name": "name: batchedc",
      "noise_percent": 0.088,
      "meta": {"algo": "Gemm", "name": "batchedc"},
      "elapsed_secs": {"host": 1.03, "gpu": 0.23},
      "calls": {"kernel_calls_per_batch": 128, "ms_per_batch": 10.6, "batches": 22, "kernel_calls": 2816},
      "bytes_per_second": ..., "items_per_second": ..., "items": ...,
      "batches": [                                    # only when --output-batches
        {"batch_ms": 10.6, "iterations_ms": [0.082, 0.083, ...]},
        ...
      ]
    },
    ...
  ],
  "summary": {"elapsed_secs": {"host": 84.9, "gpu": 10.3}, "noise_timeouts": 0}
}

One file → one ParsedExecution.
Per-sample data exists only when primbench was run with --output-batches.
"""
from __future__ import annotations

import json
from typing import Any

from .context import ParseContext, ParsedExecution
from .host_info import autofill_card
from .id import new_id
from .schema import Backend, Card, Execution,  Run, Sample,   Vendor


def parse_primbench(ctx: ParseContext) -> list[ParsedExecution]:
    with ctx.result.output_file.open() as f:
        data = json.load(f)

    execution_id = new_id()
    context = data.get("context", {})
    general = context.get("general", {})
    backend_info = general.get("backend", {})
    backend: Backend = backend_info.get("name", "cuda")
    wall_time_s = ctx.result.wall_time
    card = autofill_card(_card_from_general(general, backend_info))

    # --- Runs (and samples, when --output-batches was set) ---
    runs: list[Run] = []
    samples: list[Sample] = []

    for spec in data.get("specializations") or []:
        new_run = Run()
        new_run.run_id = new_id()
        new_run.execution_id = execution_id
        new_run.workload = _workload_name(spec)
        new_run.work_size = _work_size(spec)
        calls = spec.get("calls", {})
        elapsed = spec.get("elapsed_secs", {})
        # Mean per-call time. primbench reports ms_per_batch (a batch is N kernel calls).
        kernels_per_batch = calls.get("kernel_calls_per_batch")
        ms_per_batch = calls.get("ms_per_batch")
        new_run.mean_ms = (ms_per_batch / kernels_per_batch
                   if ms_per_batch is not None and kernels_per_batch else None)
        new_run.noise_pct = spec.get("noise_percent")
        new_run.nb_runs = calls.get("kernel_calls")
        new_run.gpu_time_s = elapsed.get("gpu")
        new_run.cpu_time_s = elapsed.get("host")
        if spec.get("bytes_per_second") is not None:
            new_run.memory_bandwidth_gbs = float(spec["bytes_per_second"]) / 1e9
        if spec.get("items_per_second") is not None:
            new_run.arithmetic_bandwidth_gflops = float(spec["items_per_second"]) / 1e9
        # Per-sample timings: only present when --output-batches was passed.
        run_samples = _samples_from_batches(spec.get("batches") or [], new_run.run_id)
        new_run.raw_config={
                "meta": spec.get("meta", {}),
                "calls": calls,
                "noise_timeout": spec.get("noise_timeout"),
                "gpu_temp_celsius": spec.get("gpu_temp_celsius"),
                "items": spec.get("items"),
                "bytes_per_item": spec.get("bytes_per_item"),
            }
        new_run.has_per_sample=len(run_samples) > 0
        runs.append(new_run)
        samples.extend(run_samples)

    # --- Execution ---
    execution = Execution(
        execution_id=execution_id,
        tool="primbench",
        scenario=ctx.scenario,
        tool_version=context.get("results_version", "unknown"),
        cmd=ctx.result.cmd,
        datetime=general.get("date"),
        backend=backend,
        wall_time_s=wall_time_s,
        raw_config={
            "context": context,                 
            "summary": data.get("summary"),
            "wall_seconds": ctx.result.wall_time,
        },
        host=ctx.host,
        card=card,
        wraps=ctx.wraps,
        std_out = str(ctx.result.std_out_file),
        std_err = str(ctx.result.std_err_file),
        primary_file=str(ctx.result.output_file)
        
    )
    return [ParsedExecution(execution=execution, runs=runs, samples=samples)]


# --- Tool-specific helpers ---

def _card_from_general(general: dict[str, Any], backend_info: dict[str, Any]) -> Card:
    """Build a Card from primbench's gpu + backend blocks. Vendor inferred from backend name."""
    gpu = general.get("gpu", {})
    name = gpu.get("name", "unknown")
    is_hip = backend_info.get("name") == "hip"
    vendor: Vendor = "amd" if is_hip else "nvidia"

    return Card(
        name=name,
        vendor=vendor,
        short_id=_short_id_from_name(name),
        arch=gpu.get("arch"),
        pci_bus_id=gpu.get("pci_bus_id"),
        driver_version=backend_info.get("driver_version"),
        runtime_version=backend_info.get("runtime_version"),
    )


def _short_id_from_name(name: str) -> str:
    """'AMD Instinct MI210' → 'mi210', 'Tesla V100-DGXS-32GB' → 'v100'."""
    for token in name.lower().replace("-", " ").replace("_", " ").split():
        if any(c.isdigit() for c in token):
            return token
    return name.lower().split()[0] if name else "unknown"


def _workload_name(spec: dict[str, Any]) -> str:
    """algo + name from meta, concatenated. e.g. algo='Gemm', name='bfsbfi64ex' → 'Gemmbfsbfi64ex'."""
    meta = spec.get("meta") or {}
    return f"{meta.get('algo', '')}{meta.get('name', '')}"
  
def _work_size(spec: dict[str, Any]) -> str:
    """algo + name from meta, concatenated. e.g. algo='Gemm', name='bfsbfi64ex' → 'Gemmbfsbfi64ex'."""
    meta = spec.get("meta") or {}
    return meta.get('work_size', '')
  
def _samples_from_batches(batches: list[dict[str, Any]], run_id: str) -> list[Sample]:
    """Flatten batches[].iterations_ms into Sample records, preserving global order and batch index."""
    samples: list[Sample] = []
    sample_index = 0
    for batch_idx, batch in enumerate(batches):
        for time_ms in batch.get("iterations_ms") or []:
            samples.append(Sample(
                run_id=run_id,
                sample_index=sample_index,
                batch_index=batch_idx,
                time_ms=float(time_ms),
            ))
            sample_index += 1
    return samples