"""Release cached CUDA resources after all detector work has drained."""
import gc

import torch


def release_cuda_resources() -> None:
    gc.collect()
    if not torch.cuda.is_initialized():
        return
    # PyTorch can retain cuBLAS workspaces after all models are destroyed.
    clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if callable(clear_workspaces):
        clear_workspaces()
    torch.cuda.empty_cache()
