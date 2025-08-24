# Topological Sampling Strategies for GFlowNets
This repository contains implementations of various sampling strategies for GFlowNets, focusing on topological sampling method: STL, LTS and baseline on policy. To run the code, create a virtual environment with python 3.11 and install the required packages using the provided `requirements.txt` file. 

### Usage
important arguments:
- `--sampler`: Type of sampler to use (default: `normal`).
- `--R0`: R0 parameter for the HyperGrid environment (default: `0.00001`).
- `--R1`: R1 parameter for the HyperGrid environment (
default: `1.0`).
- `--R2`: R2 parameter for the HyperGrid environment (default: `3.0`). 
- `--ndim`: Number of dimensions in the environment (default: 4)
- `--height`: Height of the environment (default: 16)
- `--n_iterations`: Number of iterations (default: 1000)
- `--batch_size`: Batch size (default: 16)
- `--sampler`: Sampler type (`normal`, `small_then_large` or `large_then_small`, default: `normal`)

### Example Command
```bash
python ter.py --sampler small_then_large --R0 0.00001 --R1 1.0 --R2 3.0 --ndim 3 --height 32 --n_iterations 1000 --batch_size 16 
```

to replicate experiments in the paper, modify the `parallel.sh` as needed and run to execute multiple experiments in parallel:
```bash
bash parallel.sh
```
results will be saved in `results.csv`