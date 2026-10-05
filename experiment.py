from datetime import datetime

from analysis.post_process import process_output
from experiments.experiment_a import run_experiment_A
from pathlib import Path
from experiments.experiment_b import run_experiment_B
from tools.binaries import Binaries,load_binaries

def run_and_save(path="results/final/",arch="cuda",bins=Binaries):
  for k in range(5):
    run_dir = Path(path) /"run"/ datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    savedir = Path(path) /"csv"/ datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    savedir.mkdir(parents=True, exist_ok=True)
    a_dir = savedir/"A"
    a_dir.mkdir(parents=True,exist_ok=True)
    output = run_experiment_A(root=run_dir,run_dir=run_dir,bins=bins)
    runs,executions,samples = process_output(output)
    runs.to_csv(a_dir/"runs.csv", index=False)
    executions.to_csv(a_dir/"executions.csv", index=False)
    samples.to_csv(a_dir/"samples.csv", index=False)
    protocol_path = Path("./protocols/B/") / arch
    b_dir = savedir/"B"
    b_dir.mkdir(parents=True,exist_ok=True)
    output = run_experiment_B(run_dir=run_dir,root=run_dir,protocol_path=protocol_path,bins=bins)
    runs,executions,samples = process_output(output)
    runs.to_csv(b_dir/"runs.csv", index=False)
    executions.to_csv(b_dir/"executions.csv", index=False)
    samples.to_csv(b_dir/"samples.csv", index=False)

#DO NOT FORGET TO ADD CUDA OR HIP HERE :
PATH =  "results/final/"
bins = load_binaries("binaries.json")
run_and_save(arch="cuda",path="PATH",bins=bins)
#run_and_save(arch="hip",path="PATH",bins=bins)
