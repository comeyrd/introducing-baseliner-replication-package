from datetime import datetime
from pathlib import Path
import sys

from parsers.minimal import parse_minimal
from parsers.nsys import parse_nsys
from parsers.rocprofv3 import parse_rocprof
from parsers.schema import Host
sys.path.insert(0, str(Path(__file__).parent.parent))

from parsers.context import ParseContext
from parsers.host_info import collect_host

from parsers.baseliner import parse_baseliner

import tools.baseliner as baseliner
import tools.minimal as minimal
import tools.nsys as nsys
import tools.rocprofv3 as rocprofv3
from tools.binaries import Binaries
from tools.bench_mode import BenchmarkMode


def run_experiment_B_Spec(host:Host,run_dir:Path,protocol_path:Path, device: int = 1,B="B1",bins=Binaries):
    b_dir = run_dir / B
    exec_path = b_dir / "executions.jsonl"
    runs_path = b_dir / "runs.jsonl"
    samples_path = b_dir / "samples.jsonl"
    baseliner_protocol = protocol_path/"tiny_50_500.json"
    work_size = 50
    if B == "B1":
        print(B)
        baseliner_protocol = protocol_path/"tiny_50_500.json"
        work_size = 50
    if B == "B2":
        print(B)
        baseliner_protocol = protocol_path/"tiny_10_500.json"
        work_size = 10
        
    _______ = b_dir / "warming"
    _______.mkdir(parents=True, exist_ok=True)
    baseliner.run(
        _______ / "baseliner.json",protocol_path=protocol_path/"warm.json",
        device=device
    )
    
    all_outputs = []
    # baseliner
    b__baseliner_dir = b_dir / "baseliner"
    b__baseliner_dir.mkdir(parents=True, exist_ok=True)
    result_b__baseliner = baseliner.run(
        b__baseliner_dir / "baseliner.json",protocol_path=baseliner_protocol,
        device=device,binary=bins.baseliner
    )
    if result_b__baseliner is not None:
        ctx_b__baseliner = ParseContext(result_b__baseliner, host, B, None)
        output_b__baseliner = parse_baseliner(ctx_b__baseliner)
        all_outputs.append(output_b__baseliner)
    else:
        print("[experiment] Skipping baseliner (binary not found)")

    # minimal
    b__minimal = b_dir / "minimal"
    b__minimal.mkdir(parents=True, exist_ok=True)
    result_b__minimal = minimal.run(
        b__minimal / "minimal.json",
        device=device,work_size=work_size,binary=bins.minimal
    )
    if result_b__minimal is not None:
        ctx_b__minimal = ParseContext(result_b__minimal, host, B, None)
        output_b__minimal = parse_minimal(ctx_b__minimal)
        all_outputs.append(output_b__minimal)
    else:
        print("[experiment] Skipping minimal (binary not found)")
        
    b__minimal_rocprof = b_dir / "minimal_rocprof"
    b__minimal_rocprof.mkdir(parents=True, exist_ok=True)
    minimal_cmd = minimal.run(
        b__minimal_rocprof / "minimal.json",
        device=device,work_size=work_size,run=False,binary=bins.minimal
    )
    b_minimal_rocprof = rocprofv3.run(b__minimal_rocprof/"rocprof.json",minimal_cmd,device=device,tool="minimal")
    print(b_minimal_rocprof)
    if b_minimal_rocprof is not None:
        ctx_b__minimal_rocprof = ParseContext(b_minimal_rocprof, host, B, None)
        output_b__minimal_rocprof = parse_rocprof(ctx_b__minimal_rocprof)
        all_outputs.append(output_b__minimal_rocprof)
        output_start_stop = parse_rocprof(ctx_b__minimal_rocprof,True)
        all_outputs.append(output_start_stop)

    else:
        print("[experiment] Skipping rocprof (binary not found)")
    
    b__minimal_nsys = b_dir / "minimal_nsys"
    b__minimal_nsys.mkdir(parents=True, exist_ok=True)
    minimal_cmd = minimal.run(
        b__minimal_nsys / "minimal.json",
        device=device,work_size=work_size,run=False,binary=bins.minimal
    )
    b_minimal_nsys = nsys.run(b__minimal_nsys/"nsys.json",minimal_cmd,device=device,tool="minimal")
    if b_minimal_nsys is not None:
        ctx_b__minimal_nsys = ParseContext(b_minimal_nsys, host, B, None)
        output_b__minimal_nsys = parse_nsys(ctx_b__minimal_nsys)
        all_outputs.append(output_b__minimal_nsys)
    else:
        print("[experiment] Skipping nsys (binary not found)")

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
        "experiment": B,
        "executions": exec_path if all_outputs else None,
        "runs":   runs_path if all_outputs else None,
        "samples": samples_path if all_outputs else None,
        "dir":b_dir
    }
    
    
def run_experiment_B(root: Path = Path("./results/B/"),protocol_path= Path("./protocols/B/"),run_dir=None,bins=Binaries):
    host = collect_host()
    if run_dir is None:
        run_dir = root / datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    outputs = []
    outputs.append(run_experiment_B_Spec(host,run_dir,protocol_path,B="B1",bins=bins))
    outputs.append(run_experiment_B_Spec(host,run_dir,protocol_path,B="B2",bins=bins))
    return outputs