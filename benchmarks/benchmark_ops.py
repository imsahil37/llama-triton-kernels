import torch
import triton
import sys
import os

# Fix path to import from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rms_norm import rmsnorm

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N'],  # Hidden Dimension
        x_vals=[1024, 2048, 4096, 8192], 
        line_arg='provider',
        line_vals=['torch', 'triton'],
        line_names=['PyTorch Native', 'My Optimized Kernel'], # Renamed
        styles=[('blue', '-'), ('green', '-')],
        ylabel='Throughput (GB/s)',
        plot_name='rmsnorm-performance',
        args={'M': 4096}, # Batch Size * Seq Len
    )
)
def benchmark(M, N, provider):
    x = torch.randn(M, N, device='cuda', dtype=torch.float16)
    w = torch.randn(N, device='cuda', dtype=torch.float16)
    quantiles = [0.5, 0.2, 0.8]

    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.nn.functional.rms_norm(x, (N,), w, eps=1e-6), 
            quantiles=quantiles
        )
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: rmsnorm(x, w), 
            quantiles=quantiles
        )
    
    # Calculate GB/s
    gbps = lambda ms: (2 * x.numel() * x.element_size()) / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)

if __name__ == '__main__':
    benchmark.run(show_plots=False, print_data=True)
