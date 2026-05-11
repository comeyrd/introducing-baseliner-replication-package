import subprocess
import time
from .bench_mode import BenchmarkMode
from pathlib import Path
from .process_runner import run_process,ProcessReturn

def is_available(binary: str = "./build/baseliner-blas") -> bool:
    return Path(binary).exists()


def prepare(
    output_file: Path,
    protocol_path: Path=None,
    device:int=0,
    bench_mode : BenchmarkMode = BenchmarkMode.BASELINER,
    binary: str = "./build/baseliner-blas",
    tiny:bool=False

) -> list[str]:
    if not is_available(binary):
        print(f"[baseliner] not found: {binary}, skipping.")
        return None
    cmd = [binary, "run","--device",str(device)]
    if protocol_path is not None:
      cmd.extend([ "-pf", str(protocol_path)])
    else :
        if bench_mode == BenchmarkMode.BASELINER:
            pass
        elif bench_mode == BenchmarkMode.NVBENCH:
            cmd.extend(["--nvbench"])
        elif bench_mode == BenchmarkMode.PRIMBENCH:
            cmd.extend(["--primbench"])
    if tiny:
        cmd.extend(["--tiny"])
    cmd.extend(["--output-file", str(output_file)])
    return cmd
  

def run(
    output_file: Path,
    protocol_path: Path=None,
    device:int=0,
    bench_mode : BenchmarkMode = BenchmarkMode.BASELINER,
    binary: str = "./build/baseliner-blas",
    tiny:bool=False,
    run=True
)->ProcessReturn:
  cmd = prepare(output_file,protocol_path,device,bench_mode,binary,tiny=tiny)
  stdout_path = output_file.with_name(output_file.stem + "_stdout.txt")
  stderr_path = output_file.with_name(output_file.stem + "_stderr.txt")
  proc_ret = ProcessReturn()
  proc_ret = run_process(cmd,stdout_path,stderr_path,device=device,run=run)
  proc_ret.output_file = output_file
  return proc_ret
