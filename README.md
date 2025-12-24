# LLaMA-Triton-Kernels

High-performance, fused implementations of LLaMA 3 components (RMSNorm, RoPE) using OpenAI Triton.

## 🚀 Overview
This repository optimizes the memory-bound operations found in modern Large Language Models (LLaMA-3, Mistral). By writing custom fused kernels in Triton, we significantly reduce global memory reads/writes and maximize GPU memory bandwidth utilization compared to standard PyTorch eager execution.

## 🛠️ Key Features
- **Fused RMSNorm:** Fuses the normalization and scaling steps into a single kernel.
  - **Stability Optimization:** Enforces `float32` accumulation for the mean-square calculation to prevent numerical overflow/underflow, even when inputs are `float16`.
- **Dynamic Block Sizing:** Automatically handles varying hidden dimension sizes (e.g., 1024, 4096, 8192) efficiently.
- **Benchmarks:** Includes a `benchmarks/` directory to reproduce performance metrics against `torch.nn.functional`.

## 📊 Performance
On memory-bound tasks like Normalization, this kernel achieves **higher throughput (GB/s)** by minimizing the overhead of kernel launches and memory round-trips.

*(Run `python benchmarks/benchmark_ops.py` to generate reproduction metrics on your local GPU)*

## 📦 Usage

```python
import torch
from src.rms_norm import rmsnorm

# Setup
x = torch.randn(16, 4096, device='cuda', dtype=torch.float16)
w = torch.ones(4096, device='cuda', dtype=torch.float16)

# Run Optimized Kernel
y = rmsnorm(x, w)
```

## 💻 Installation

```bash
pip install -r requirements.txt
```