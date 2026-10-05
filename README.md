# Reproducibility Package — Baseliner

Reproducibility package for the paper *"Baseliner: A Plugin-Oriented, Hardware-Agnostic GPU Benchmarking Library"* (Eyraud & Lamothe, Polytechnique Montréal).
It also contains now the results for the additional_analysis.

If you want to reproduce the experiment on other benchmarks, see : [Reproduce_result.MD](Reproduce_result.MD)
## Requirements

- CMake ≥ 3.15
- C++17 compiler (clang++ recommended)
- **CUDA 12** (NVIDIA) and/or **ROCm 7** (AMD) with `rocprofv3`
- Python with the packages in `requirements.txt`

## Build

The build fetches [blas-baseliner](https://github.com/comeyrd/blas-baseliner-benchmark) and all its dependencies automatically via CMake FetchContent.

Presets are in CMakePresets.txt, you can edit the host compilers to match your own. (g++-11 is not supported)

**NVIDIA (CUDA):**
```bash
cmake -B build --preset release-cuda
```

**AMD (HIP/ROCm):**
```bash
cmake -B build --preset release-hip
```

and then 
```bash
cd build & make -j
```


Binaries are placed under `build/`.

## Running the experiments

Install Python dependencies:
```bash
pip install -r requirements.txt
```

Edit the last lines of `experiment.py` to select your target architecture (`cuda` or `hip`), then run:
```bash
python experiment.py
```

This runs both experiments (A: cross-library comparison, B: vendor profiler comparison) five times and writes results to `results/final/<timestamp>/`.

Each run produces `A/` and `B/` subdirectories containing `runs.csv`, `executions.csv`, and `samples.csv`.

## Pre-existing results

The raw results used in the paper are archived in `light-results.tar`. Extract them with:
```bash
mkdir -p ./results/final && tar xf light-results.tar -C ./results/final
```

## Generating the paper results

The results used in the paper are present in [result.txt](result.txt).
You can re-compute the paper tables using the pre-existing results, or with your own experiment results.

Open and run `paper_results.ipynb` (or `additional_plots.ipynb` for supplementary figures) with Jupyter. The notebooks read from the results present in results/final and reproduce every table in the paper.


## Additional Experiments 

Edit the last lines of `additional_experiment.py` to select your target architecture (`cuda` or `hip`), lock the clocks of your GPU, then run:
```bash
python additional_experiment.py
```

The raw results used in the additional_experiment are archived in `additional_results.tar`. Extract them with : 
```bash
mkdir -p ./results/nvidia && mkdir -p ./results/amd && tar xf additional_results.tar -C ./results/
```

Open and run `additional_analysis_(amd/nvidia).ipynb` with Jupyter. The two notebooks reads from the results in the archive and reproduce plots present in the chapter.