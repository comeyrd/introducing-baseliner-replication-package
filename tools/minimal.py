import subprocess
import time
from pathlib import Path
from .process_runner import run_process,ProcessReturn


def is_available(binary: str = "./build/minimal-blas") -> bool:
    return Path(binary).exists()


def prepare(
    output_file: Path,
    repetitions=500,
    work_size=10,
    timed=True,
    binary: str = "./build/minimal-blas",
    device=0,
) -> list[str]:
    cmd = [binary,str(repetitions),str(work_size),str(device)]
    if timed :
      cmd.append("timed")
      cmd.append(str(output_file))
    return cmd
    
def run(
    output_file: Path,
    repetitions=500,
    work_size=10,
    timed=True,
    binary: str = "./build/minimal-blas",
    device=0,run=True
) -> ProcessReturn:
    if not is_available(binary):
        print(f"[minimal] not found: {binary}, skipping.")
        return None

    stdout_path = output_file.with_name(output_file.stem + "_stdout.txt")
    stderr_path = output_file.with_name(output_file.stem + "_stderr.txt")
    cmd = prepare(output_file,repetitions,work_size,timed,binary,device)
    print(f"[minimal] running: {' '.join(cmd)}")
    proc_ret = ProcessReturn()

    proc_ret = run_process(cmd,stdout_path,stderr_path,device=device,run=run)
    proc_ret.output_file = output_file
    return proc_ret