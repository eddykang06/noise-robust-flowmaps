"""Multi-GPU correctness of src/training.py's data-parallel path, under torchrun: every rank starts from rank 0's
weights (broadcast), takes STEPS steps of the config's objective on its own data, averages the gradients
(`average_gradients`) and updates; the ranks' weights must then agree bitwise and every loss be finite.
    torchrun --nproc_per_node <n> ddp_check.py <config> [key=value ...]"""
import sys

import torch
import torch.distributed as dist

from src.config import kwargs, load
from src.models import MODELS
from src.objectives import OBJECTIVES
from src.training import average_gradients, build_dataset, build_optimizer, distributed

STEPS = 5

cfg = load(sys.argv[1], ["slug=ddp-check", *sys.argv[2:]])
rank, world = distributed()
device = f"cuda:{torch.cuda.current_device()}"
torch.manual_seed(cfg.seed + rank)
if rank == 0:
    build_dataset(cfg)   # rank 0 stores the corrupted set first, as train() does
dist.barrier()
data = build_dataset(cfg)
net = MODELS[cfg.model["name"]](**kwargs(cfg.model)).to(device)
for t in net.state_dict().values():
    dist.broadcast(t, 0)
opt, _ = build_optimizer(net, {**cfg.train, "warmup_steps": 0})
per_rank = cfg.train["batch_size"] // world
losses = []
for step in range(STEPS):
    idx = torch.arange(per_rank) + (step * world + rank) * per_rank   # disjoint data per rank and step
    loss, _ = OBJECTIVES[cfg.objective["name"]](net, data[idx].to(device), **kwargs(cfg.objective))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    average_gradients(net, world)
    opt.step()
    losses.append(loss.item())
flat = torch.cat([p.detach().flatten() for p in net.parameters()])
gathered = [torch.empty_like(flat) for _ in range(world)]
dist.all_gather(gathered, flat)
finite = torch.tensor(float(all(torch.isfinite(torch.tensor(losses)))), device=device)
dist.all_reduce(finite, op=dist.ReduceOp.MIN)   # 1 only if every rank's losses are finite
if rank == 0:
    agree = all(torch.equal(gathered[0], g) for g in gathered[1:])
    print(f"RESULT ddp_check: world {world}, {STEPS} steps of {per_rank}/rank, weights bitwise equal across ranks "
          f"{agree}, losses finite on every rank {bool(finite.item())}, rank-0 losses {[round(x, 4) for x in losses]}",
          flush=True)
dist.destroy_process_group()
