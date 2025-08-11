import os
import torch
import torch.distributed as dist


def suppress_output(rank):
    """Suppress printing on the current device. Force printing with `force=True`."""
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if force:
            builtin_print("rank #%d:" % rank, *args, **kwargs)
        elif rank == 0:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


# def init_distributed() -> torch.device:
#     """Initialize the model for distributed inference."""
#     # Initialize distributed inference
#     world_size = int(os.environ.get("WORLD_SIZE", 1))
#     rank = int(os.environ.get("RANK", 0))
#     if world_size > 1:
#         dist.init_process_group(
#             backend="nccl", init_method="env://", world_size=world_size, rank=rank
#         )
#     torch.xpu.set_device(rank)
#     device = torch.device(f"xpu:{rank}")

#     # Warm up NCCL to avoid first-time latency
#     if world_size > 1:
#         x = torch.ones(1, device=device)
#         dist.all_reduce(x)
#         torch.xpu.synchronize(device)

#     suppress_output(rank)
#     return device

def init_distributed() -> torch.device:

    torch.xpu.manual_seed(123)  # set a seed number
    os.environ['MASTER_ADDR'] = '127.0.0.1'  # your master address
    os.environ['MASTER_PORT'] = '29500'  # your master port

    
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    if world_size > 1 and not dist.is_initialized():
        # dist.init_process_group(backend="ccl", init_method="env://",
        #                         world_size=world_size, rank=rank)

        # Initialize the process group with ccl backend
        init_method = 'tcp://' + '127.0.0.1' + ':' + '29500'
        dist.init_process_group(backend='ccl', init_method=init_method,
                                world_size=world_size, rank=rank)


    # XPU device per rank
    torch.xpu.set_device(rank)
    device = torch.device(f"xpu:{rank}")

    # Optional warm-up
    if world_size > 1:
        x = torch.ones(1, device=device)
        dist.all_reduce(x)
        torch.xpu.synchronize(device)

    suppress_output(rank)
    return device