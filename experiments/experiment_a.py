from datetime import datetime
from pathlib import Path
import sys

from parsers.schema import Host
sys.path.insert(0, str(Path(__file__).parent.parent))

from parsers.context import ParseContext
from parsers.host_info import collect_host
from parsers.baseliner import parse_baseliner
from parsers.nvbench import parse_nvbench
from parsers.primbench import parse_primbench
from tools.binaries import Binaries
import tools.baseliner as baseliner
import tools.nvbench as nvbench
import tools.primbench as primbench
from tools.bench_mode import BenchmarkMode


def run_experiment_A_Spec(host:Host,run_dir:Path, device: int = 1,bench_mode:BenchmarkMode=BenchmarkMode.BASELINER,bins=Binaries):

    A = "A1"
    if bench_mode == BenchmarkMode.BASELINER:
        A = "A1"
    elif bench_mode == BenchmarkMode.PRIMBENCH:
        A = "A2"
    elif bench_mode == BenchmarkMode.NVBENCH:
        A = "A3"
        
    # --- A1: baseliner defaults (500 reps, batch size 25) ---
    a_dir = run_dir / A
    exec_path = a_dir / "executions.jsonl"
    runs_path = a_dir / "runs.jsonl"
    samples_path = a_dir / "samples.jsonl"

    all_outputs = []

    # Baseliner
    a__baseliner_dir = a_dir / "baseliner"
    a__baseliner_dir.mkdir(parents=True, exist_ok=True)
    result_a__baseliner = baseliner.run(
        a__baseliner_dir / "baseliner.json",
        bench_mode=bench_mode,
        device=device,binary=bins.baseliner
    )
    if result_a__baseliner is not None:
        ctx_a__baseliner = ParseContext(result_a__baseliner, host, A, None)
        output_a__baseliner = parse_baseliner(ctx_a__baseliner)
        all_outputs.append(output_a__baseliner)
    else:
        print("[experiment] Skipping baseliner (binary not found)")

    # nvbench
    a__nvbench_dir = a_dir / "nvbench"
    a__nvbench_dir.mkdir(parents=True, exist_ok=True)
    result_a__nvbench = nvbench.run(
        a__nvbench_dir / "nvbench.json",
        bench_mode=bench_mode,
        device=device,binary=bins.nvbench
    )
    if result_a__nvbench is not None:
        ctx_a__nvbench = ParseContext(result_a__nvbench, host, A, None)
        output_a__nvbench = parse_nvbench(ctx_a__nvbench)
        all_outputs.append(output_a__nvbench)
    else:
        print("[experiment] Skipping nvbench (binary not found)")

    # primbench
    a__primbench_dir = a_dir / "primbench"
    a__primbench_dir.mkdir(parents=True, exist_ok=True)
    result_a__primbench = primbench.run(
        a__primbench_dir / "primbench.json",
        bench_mode=bench_mode,
        device=device,binary=bins.primbench
    )
    if result_a__primbench is not None:
        ctx_a__primbench = ParseContext(result_a__primbench, host, A, None)
        output_a__primbench = parse_primbench(ctx_a__primbench)
        all_outputs.append(output_a__primbench)
    else:
        print("[experiment] Skipping primbench (binary not found)")

    # Write JSONL only if we have any outputs
    if all_outputs:
        for outputs in all_outputs:
            for parsed in outputs:
                with exec_path.open("a") as f:
                    f.write(parsed.execution.model_dump_json() + "\n")
                with runs_path.open("a") as f:
                    for run in parsed.runs:
                        f.write(run.model_dump_json() + "\n")
                with samples_path.open("a") as f:
                    for sample in parsed.samples:
                        f.write(sample.model_dump_json() + "\n")

    return {
        "experiment": A,
        "executions": exec_path if all_outputs else None,
        "runs":   runs_path if all_outputs else None,
        "samples": samples_path if all_outputs else None,
        "dir":a_dir
    }
    
    
def run_experiment_A(root: Path = Path("./results/A/"),run_dir=None,bins=Binaries):
    host = collect_host()
    if run_dir is None:
        run_dir = root / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    outputs = []
    outputs.append(run_experiment_A_Spec(host,run_dir,bench_mode=BenchmarkMode.BASELINER,bins=bins))
    outputs.append(run_experiment_A_Spec(host,run_dir,bench_mode=BenchmarkMode.PRIMBENCH,bins=bins))
    outputs.append(run_experiment_A_Spec(host,run_dir,bench_mode=BenchmarkMode.NVBENCH,bins=bins))
    return outputs
