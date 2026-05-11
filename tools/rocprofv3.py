import subprocess
import time
from pathlib import Path
from .process_runner import run_process, ProcessReturn
import shutil


def is_available(binary:str="rocprofv3") -> bool:
    return shutil.which(binary) is not None

def run(
    output_file: Path,
    process:ProcessReturn,
    tool:str,
    binary: str = "rocprofv3",
    device:int=0
) -> ProcessReturn:
    if not is_available(binary):
        print(f"[rocprofv3] not found: {binary}, skipping.")
        return None

    stdout_path = output_file.parent / "rocprofv3_stdout.txt"
    stderr_path = output_file.parent / "rocprofv3_sterr.txt"
    output_file_stripped = output_file.with_suffix("")
    full_cmd = [binary,"--kernel-trace","--kernel-rename","-o",str(output_file_stripped),"-f","csv","--"]
    full_cmd.extend(process.cmd)
    print(f"[rocprofv3] running: {' '.join(full_cmd)}")
    true_output_file = output_file_stripped.with_name(
        output_file_stripped.name + "_kernel_trace.csv"
    )
    proc_ret = run_process(full_cmd,stdout_path,stderr_path,device=device)
    proc_ret.output_file = true_output_file
    proc_ret.sub_ret = process
    proc_ret.sub_tool = tool
    return proc_ret