
import subprocess
import time
from pathlib import Path
from .process_runner import run_process,ProcessReturn
from .bench_mode import BenchmarkMode


def is_available(binary: str = "./build/primbench-blas") -> bool:
    return Path(binary).exists()


def prepare(
    output_file: Path,
    binary: str = "./build/primbench-blas",
    device:int=0,
    bench_mode : BenchmarkMode = BenchmarkMode.BASELINER,
) -> list[str]:
  cmd = [binary,"--json-out", str(output_file),"--output-batches"]
  if bench_mode == BenchmarkMode.BASELINER:
   cmd.extend([
            "--min-gpu-ms-per-batch", "0.001",
            "--batch-window-size", "500",
            "--min-secs", "0.001",
            "--noise-tolerance-percent", "1e9",
            "--noise-timeout-secs", "1e9",
            "--min-gpu-temp","30",
            "--max-gpu-temp","80"
        ])
  elif bench_mode == BenchmarkMode.NVBENCH:
    cmd.extend([
            "--min-secs", "0.5",
            "--noise-tolerance-percent", "0.5",
            "--noise-timeout-secs", "200",
        "--min-gpu-temp","45"])
  elif bench_mode == BenchmarkMode.PRIMBENCH:
    cmd.extend(["--min-gpu-temp","45"])
  return cmd
    
def run(
    output_file: Path,
    binary: str = "./build/primbench-blas",
    device:int=0,
    bench_mode : BenchmarkMode = BenchmarkMode.BASELINER,
) -> ProcessReturn:
    if not is_available(binary):
        print(f"[primbench] not found: {binary}, skipping.")
        return None

    stdout_path = output_file.parent / "primbench_stdout.txt"
    stderr_path = output_file.parent / "primbench_sterr.txt"

    cmd = prepare(output_file,binary,device,bench_mode)
    process_result = ProcessReturn()
    process_result = run_process(cmd,stdout_path,stderr_path,device=device,extra_env={
                "CUDA_VISIBLE_DEVICES": str(device),
                "HIP_VISIBLE_DEVICES": str(device),
            },run=run)
    process_result.output_file = output_file
    
    return process_result