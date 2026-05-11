import os
import shutil
import subprocess
import time
from pathlib import Path


class ProcessReturn:
    cmd: str
    wall_time: float
    std_out_file: Path
    std_err_file: Path
    output_file: Path
    extra_file: Path=None
    ran:bool=False
    sub_tool:str=None
    sub_ret=None

def lock_clocks_nvidia(device:int)->list[list[str]]:
    return [["sudo","nvidia-smi","-i",str(device),"-pm","1"],["sudo", "nvidia-smi" ,"--lock-gpu-clocks=tdp,tdp","-i",str(device)]]
def reset_clocks_nvidia(device:int)->list[list[str]]:
    return [["sudo","nvidia-smi","-i",str(device),"-pm","0"],["sudo", "nvidia-smi", "--reset-gpu-clocks"]]

    
def lock_clocks(device:int):
    lock_cmd= []
    if shutil.which("nvidia-smi"):
        lock_cmd = lock_clocks_nvidia(device)
    # if shutil.which("rocm-smi"):
    #     ##
    for cmd in lock_cmd:
        subprocess.run(cmd)

def unlock_clocks(device:int):
    unlock_cmd= []
    if shutil.which("nvidia-smi"):
        unlock_cmd = reset_clocks_nvidia(device)
    # if shutil.which("rocm-smi"):
    #     ##
    for cmd in unlock_cmd:
        subprocess.run(cmd)

def run_process(cmd, stdout_path: Path, stderr_path: Path,extra_env: dict[str, str] = None,device:int=0,run:bool=True) -> ProcessReturn:
    print(f"[] running: {' '.join(cmd)}")

    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    if extra_env is not None:
        env.update(extra_env)
    #lock_clocks(device)
    t0 = time.perf_counter()
    if run:
        with stdout_path.open("w") as out_f, stderr_path.open("w") as err_f:
            proc = subprocess.run(cmd, stdout=out_f, stderr=err_f, text=True, env=env)
    run_ret = ProcessReturn()
    if run:
        run_ret.cmd = ' '.join(cmd)
    else:
        run_ret.cmd = cmd
    run_ret.wall_time = time.perf_counter() - t0
    #unlock_clocks(device)
    run_ret.std_out_file = stdout_path
    run_ret.std_err_file = stderr_path
    run_ret.ran = True
    return run_ret