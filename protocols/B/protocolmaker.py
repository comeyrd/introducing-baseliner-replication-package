#!/usr/bin/env python3
"""Convert the newest baseliner json into the older configs.

Usage: python convert_baseliner.py new_config.json [out_dir]

Only 3 things change per output (edit PROFILES below):
  - work_size
  - Benchmark options
  - recipe (the 'sweep' is removed)
Doc-4 style output also keeps only N randomly chosen workloads.
"""
import copy
import json
import random
import sys
from pathlib import Path

OLD_BENCH = {"min_gpu_temp": "50.000000", "flush": "0", "dynamic_batch": "1", "block": "0"}
WARM_BENCH = {"min_gpu_temp": "45.000000", "flush": "0", "dynamic_batch": "1", "block": "1",
             "warm_cool": "1", "warm_cool_timeout": "30"}

PROFILES = {
    "tiny_10_500.json": {"work_size": "10", "benchmark": OLD_BENCH},
    "tiny_50_500.json": {"work_size": "50", "benchmark": OLD_BENCH},
    "warm.json": {"work_size": "10", "benchmark": WARM_BENCH, "pick": 2},
}


def build(src, prof):
    d = copy.deepcopy(src)

    for p in d["presets"].values():                      # 1. work size
        ws = p["default"]["options"].get("Workload", {}).get("work_size")
        if ws:
            ws["value"] = prof["work_size"]

    bench = d["presets"]["Benchmark"]["default"]["options"]["Benchmark"]   # 2. benchmark
    for k, v in prof["benchmark"].items():
        bench[k]["value"] = v

    for recipe in d["recipes"].values():                 # 3. recipe
        recipe.pop("sweep", None)

    if "pick" in prof:                                   # doc-4 style: random workloads
        camp = d["campaigns"][0]
        camp["workloads"] = random.sample(camp["workloads"], min(prof["pick"], len(camp["workloads"])))
    return d


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
    out.mkdir(parents=True, exist_ok=True)
    for fname, prof in PROFILES.items():
        (out / fname).write_text(json.dumps(build(src, prof), indent=2))
        print("wrote", out / fname)


if __name__ == "__main__":
    main()