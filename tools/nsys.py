import subprocess
import time
from pathlib import Path
from .process_runner import run_process,ProcessReturn
import shutil


def is_available(binary:str="nsys") -> bool:
    return shutil.which(binary) is not None

def run(
    output_file: Path,
    process:ProcessReturn,
    tool:str,
    binary: str = "nsys",
    device:int=0
) -> ProcessReturn:
    if not is_available(binary):
        print(f"[nsys] not found: {binary}, skipping.")
        return None

    stdout_path = output_file.with_name(output_file.stem + "_stdout.txt")
    stderr_path = output_file.with_name(output_file.stem + "_stderr.txt")
    output_file_stripped = output_file.with_suffix("")
    full_cmd = [binary,"profile","-o",str(output_file_stripped),"--force-overwrite","true"]
    full_cmd.extend(process.cmd)
    print(f"[nsys] running: {' '.join(full_cmd)}")
    true_output_file = output_file.with_suffix(".nsys-rep")
    proc_ret = run_process(full_cmd,stdout_path,stderr_path,device=device)
    new_output = output_file.with_name(output_file.stem)
    nsys_cmd = ["nsys", "stats", f"--output={new_output}", "--report=cuda_kern_exec_trace",true_output_file]
    subprocess.run(nsys_cmd)
    proc_ret.extra_file = true_output_file
    proc_ret.output_file = new_output.with_name(new_output.stem+"_cuda_kern_exec_trace.csv")
    proc_ret.sub_tool = tool
    proc_ret.sub_ret = process
    return proc_ret