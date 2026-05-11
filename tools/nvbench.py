
import subprocess
import time
from pathlib import Path
from .process_runner import run_process,ProcessReturn
from .bench_mode import BenchmarkMode


def is_available(binary: str = "./build/nvbench-blas") -> bool:
    return Path(binary).exists()


def prepare(
    output_file: Path,
    binary: str = "./build/nvbench-blas",
    device:int=0,
    bench_mode : BenchmarkMode = BenchmarkMode.BASELINER,
) -> list[str]:
    csv_file = output_file.with_suffix(".csv")
    cmd = [binary,"--device",str(device),"--json", str(output_file),"--csv",str(csv_file)]
    if bench_mode == BenchmarkMode.BASELINER:
        cmd.extend(["--min-samples" ,"499" ,"--max-noise", "100" ,"--timeout" ,"9999" ,"--min-time" ,"0"])
    elif bench_mode == BenchmarkMode.NVBENCH:
        pass
    elif bench_mode == BenchmarkMode.PRIMBENCH:
        return []
    return cmd

def run(
    output_file: Path,
    binary: str = "./build/nvbench-blas",
    device:int=0,
    bench_mode : BenchmarkMode = BenchmarkMode.BASELINER,run:bool=True
) -> ProcessReturn:
    if not is_available(binary):
        print(f"[nvbench] not found: {binary}, skipping.")
        return None

    stdout_path = output_file.with_name(output_file.stem + "_stdout.txt")
    stderr_path = output_file.with_name(output_file.stem + "_stderr.txt")

    cmd = prepare(output_file,binary,device,bench_mode)
    if cmd != []:
        proc_ret = run_process(cmd,stdout_path,stderr_path,device=device,run=run)
        proc_ret.output_file = output_file
        proc_ret.extra_file = output_file.with_suffix(".csv")
        
        return proc_ret
    return None