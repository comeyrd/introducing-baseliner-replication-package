# Reproducing the Experiment on Another Benchmark

This guide explains how to run the experiment on your own benchmark.

## Prerequisites

- Your benchmark must be implemented with [Baseliner v1.0](https://github.com/comeyrd/gpu-kernel-baseliner/tree/v1.0).
- You need [baseliner-adapter v1.0](https://github.com/comeyrd/baseliner-adapter/tree/v1.0) to generate the NVBench, PrimBench, and Minimal port binaries.

## Steps

### 1. Build the binaries

Use baseliner-adapter to compile the NVBench, PrimBench, and Minimal ports of your benchmark.

### 2. Register the binaries

Update `binaries.json` with the path to each compiled binary.

### 3. Generate the default protocol file

Run your benchmark binary with Baseliner's `gen` command:

```bash
./<your_binary> gen --default-pf
```

### 4. Generate the three experiment protocols

Run `protocolmaker` on the default protocol file:

```bash
python ./protocols/B/protocolmaker.py <DEFAULT_PROTOCOL_PATH> ./protocols/B/<BACKEND>/
```

Replace `<BACKEND>` with `cuda` or `hip`, depending on your GPU platform.

### 5. Run the experiment

Run `experiment.py` or `additional_experiment.py` to execute the experiment on your benchmark. See the [README](./README.md) for detailed instructions.