from datetime import datetime

from analysis.post_process import process_output
from experiments.experiment_a import run_experiment_A
from pathlib import Path
from experiments.experiment_b import run_experiment_B
from tools.binaries import load_binaries,Binaries

def run_and_save(path="results/new/",arch="cuda",bins=Binaries):
  for k in range(5):
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = Path(path) / "source" / timestamp
    savedir = Path(path) / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    protocol_path = Path("./protocols/B/") / arch
    savedir.mkdir(parents=True,exist_ok=True)
    output = run_experiment_B(run_dir=run_dir,root=run_dir,protocol_path=protocol_path,bins=bins)
    runs,executions,samples = process_output(output)
    runs.to_csv(savedir/"runs.csv", index=False)
    executions.to_csv(savedir/"executions.csv", index=False)
    samples.to_csv(savedir/"samples.csv", index=False)

bins = load_binaries("binaries.json")
run_and_save(arch="cuda", bins=bins,path="results/nvidia")
#run_and_save(arch="hip", bins=bins,path="results/amd")