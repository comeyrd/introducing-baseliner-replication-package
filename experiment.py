from datetime import datetime

from analysis.post_process import process_output
from experiments.experiment_a import run_experiment_A
from pathlib import Path
from experiments.experiment_b import run_experiment_B

def run_and_save(path="results/final/",arch="cuda"):
  for k in range(5):
    run_dir = Path(path) / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    a_dir = run_dir/"A"
    a_dir.mkdir(parents=True,exist_ok=True)
    output = run_experiment_A(root=run_dir,run_dir=run_dir)
    runs,executions,samples = process_output(output)
    runs.to_csv(a_dir/"runs.csv", index=False)
    executions.to_csv(a_dir/"executions.csv", index=False)
    samples.to_csv(a_dir/"samples.csv", index=False)
    protocol_path = Path("./protocols/B/") / arch
    b_dir = run_dir/"B"
    b_dir.mkdir(parents=True,exist_ok=True)
    output = run_experiment_B(run_dir=run_dir,root=run_dir,protocol_path=protocol_path)
    runs,executions,samples = process_output(output)
    runs.to_csv(b_dir/"runs.csv", index=False)
    executions.to_csv(b_dir/"executions.csv", index=False)
    samples.to_csv(b_dir/"samples.csv", index=False)

#DO NOT FORGET TO ADD CUDA OR HIP HERE : 
run_and_save(arch="cuda")
#run_and_save(arch="hip")