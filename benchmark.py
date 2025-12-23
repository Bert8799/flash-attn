# Modified by Bert8799 on 2025-12-24
import math
import torch
from torch.nn import functional as F

import flash_attn


# Use small model params, otherwise slower than manual attention. See caveats in README.
batch_size = 16
n_head = 12
seq_len = 64
head_embd = 64

q = torch.randn(batch_size, n_head, seq_len, head_embd).cuda()
k = torch.randn(batch_size, n_head, seq_len, head_embd).cuda()
v = torch.randn(batch_size, n_head, seq_len, head_embd).cuda()

print('=== profiling manual attention ===')

# Our minimal flash attention aims to be faster than this by avoiding HBM read/writes of N^2 matrices.
def manual_attn(q, k, v):
    att = (q @ k.transpose(-2, -1) * (1.0 / math.sqrt(k.size(-1))))
    att = F.softmax(att, dim=-1)
    y = att @ v
    return y

with torch.autograd.profiler.profile(use_device='cuda') as prof:
    manual_result = manual_attn(q, k, v)
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=10))

print('=== profiling flash attention v1 === ')
with torch.autograd.profiler.profile(use_device='cuda') as prof:
    minimal_result = flash_attn.forward_v1(q, k, v)
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=10))
print('attn values sanity check:', torch.allclose(minimal_result, manual_result, rtol=0, atol=1e-02))
print()

print('=== profiling flash attention v2 === ')
with torch.autograd.profiler.profile(use_device='cuda') as prof:
    minimal_result = flash_attn.forward_v2(q, k, v)
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=10))
print('attn values sanity check:', torch.allclose(minimal_result, manual_result, rtol=0, atol=1e-02))
print()