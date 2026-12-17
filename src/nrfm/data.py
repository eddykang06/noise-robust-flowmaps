"""Batches and minibatch streams.

A `Batch` carries any data modality: `x` is `[B, ...]` (toys `[B, 2]`, images
`[B, C, H, W]`, proteins `[B, L, 3]`), `mask` marks real entries in padded
data with 1 and padding with 0, over a leading part of `x`'s shape (proteins
`[B, L]`: one entry per residue), `sigma` is each sample's observation-noise
level (0 for clean) and `cond` is optional conditioning. `nongaussian` marks samples a
non-Gaussian corruption touched (src/nrfm/corrupt.py: blur); `index`, each sample's row in its dataset's
source files, where a dataset records it (ImageNet). `x_std`, if set, is the per-element std
of a posterior around `x` (ImageNet's VAE posterior): training draws x + x_std * eps afresh each
step (`resample`). `t` and `r`, set only by the two samplers below, are each sample's path times for
this step, which the objective then uses instead of drawing its own.

Three minibatch streams. `batches`: images uniform at random, the objective draws the times and masks
the noisy samples that drew a time below their level. `TimeFirstSampler`: the times first, then an
image admissible at each, so nothing is masked. `RejectionSampler`: images and times as `batches`
and the objective draw them, but a pair the image does not admit is drawn again instead of masked,
so the batch is full. `PhantomNoisy` wraps either sampler for the time-matched clean control: the
sampler's stream as it is, every noisy image swapped for a random clean one, t and r kept.
"""

from collections.abc import Callable
from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # for data preparation and metrics; training needs CUDA
# TF32 off by default (PyTorch enables it for cuDNN convolutions); `train.precision: tf32` turns it on (src/nrfm/training.py).
# Set once here, where training, the sigma estimator and evaluation all import from.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@dataclass
class Batch:
    x: Tensor
    sigma: Tensor
    mask: Tensor | None = None
    cond: Tensor | None = None
    x_std: Tensor | None = None
    nongaussian: Tensor | None = None
    index: Tensor | None = None
    t: Tensor | None = None
    r: Tensor | None = None

    def map(self, fn) -> "Batch":
        """Apply `fn` to every tensor field that is set."""
        return replace(self, **{f.name: fn(v) for f in fields(self)
                                if (v := getattr(self, f.name)) is not None})

    def __getitem__(self, idx) -> "Batch":
        return self.map(lambda v: v[idx])

    def to(self, device) -> "Batch":
        return self.map(lambda v: v.to(device))

    def resample(self) -> "Batch":
        """A fresh draw x + x_std * eps from the posterior; itself (no randomness used) without one."""
        if self.x_std is None:
            return self
        return replace(self, x=self.x + self.x_std * torch.randn_like(self.x), x_std=None)

    def __len__(self) -> int:
        return len(self.x)


def batches(data: Batch, batch_size: int):
    """Infinite stream of random minibatches from an in-memory dataset."""
    while True:
        yield data[torch.randint(len(data), (batch_size,), device=data.x.device)]


class TimeFirstSampler:
    """Time-first minibatches, after Ambient Omni's sampler (github.com/giannisdaras/ambient-omni,
    pixel-diffusion/torch_utils/misc.py `InfiniteSampler`): each slot of a batch draws its path times
    (t, r) first, with the objective's own time sampler `times(n, generator) -> (t, r)`, unchanged, and
    then takes the next image of a shuffled pass over the dataset that is admissible at t, that is with
    `threshold[i] < t` (src/nrfm/path.py `time_threshold`: -inf for a clean image, its level plus the margin
    for a noisy one). As in Omni, an image the walk passes over because it is not admissible at the
    slot's t is skipped for this pass; it comes round again in the next. So nothing is masked, every
    slot is a usable (image, t, r), the time distribution is the objective's, and at every t the image
    is uniform over those admissible at it among the ones this pass has not yet reached (each pass is a
    fresh uniform permutation). Yields `(index, t, r)`, all CPU tensors, `index` into the dataset.

    One generator (`seed`) drives the times and the passes; each pass is `randperm` under a seed drawn
    from it, so `state_dict` is tiny (the generator's state, the pass's seed and position) and
    `load_state_dict` resumes the stream bitwise. Each rank runs its own, seeded seed + rank, as the
    uniform stream does. Raises if no image is admissible at a drawn t (more than two passes walked
    without a hit): a dataset without clean images and a time below every threshold."""

    def __init__(self, threshold: Tensor, batch_size: int, times: Callable[[int, torch.Generator], tuple[Tensor, Tensor]],
                 seed: int):
        if len(threshold) == 0:
            raise ValueError("no images to sample")
        self.threshold = threshold.detach().cpu().tolist()
        self.batch_size, self.times = batch_size, times
        self.gen = torch.Generator().manual_seed(seed)
        self.pass_seed, self.pos, self.order = None, 0, []
        self._new_pass()

    def _new_pass(self):
        self.pass_seed = int(torch.randint(2 ** 62, (1,), generator=self.gen))
        self.order = torch.randperm(len(self.threshold), generator=torch.Generator().manual_seed(self.pass_seed)).tolist()
        self.pos = 0

    def _next_admissible(self, t: float) -> int:
        """The next image of the walk with threshold < t; images passed over wait for the next pass."""
        for _ in range(2 * len(self.order) + 1):
            if self.pos == len(self.order):
                self._new_pass()
            i = self.order[self.pos]
            self.pos += 1
            if self.threshold[i] < t:
                return i
        raise ValueError(f"no image is admissible at t = {t}: every threshold is >= {min(self.threshold)}")

    def __iter__(self):
        return self

    def __next__(self) -> tuple[Tensor, Tensor, Tensor]:
        t, r = self.times(self.batch_size, self.gen)
        index = torch.tensor([self._next_admissible(ti) for ti in t.tolist()], dtype=torch.long)
        return index, t, r

    def state_dict(self) -> dict:
        return {"gen": self.gen.get_state(), "pass_seed": self.pass_seed, "pos": self.pos}

    def load_state_dict(self, state: dict):
        self.gen.set_state(state["gen"].cpu())  # a checkpoint loaded with map_location moves it to the GPU
        self.pass_seed, self.pos = state["pass_seed"], state["pos"]
        self.order = torch.randperm(len(self.threshold), generator=torch.Generator().manual_seed(self.pass_seed)).tolist()


MAX_ROUNDS = 10_000  # of redraws before `RejectionSampler` gives up on a slot


class RejectionSampler:
    """Image-first minibatches with rejection: each slot draws an image uniformly at random and then its
    path times (t, r) from the objective's own time sampler `times(n, generator) -> (t, r)`, unchanged,
    exactly as the uniform stream and the objective do, and keeps the pair only if the image is
    admissible at t, that is with `threshold[i] < t` (src/nrfm/path.py `time_threshold`); a slot whose pair
    is rejected draws both again, until it holds an admissible one. So the pairs the objective would
    mask are discarded before the forward pass, every slot is a usable (image, t, r), and each slot's
    pair follows the law of the pairs the masked loss keeps under uniform sampling: the uniform
    stream's (image, t, r) law conditioned on admissibility. Unlike `TimeFirstSampler`, which keeps the
    objective's time distribution and conditions the image on t, this tilts the times towards those
    more images admit and draws clean images more often than their share. Yields `(index, t, r)`,
    all CPU tensors, `index` into the dataset.

    Each round draws a whole batch of images and times and takes the admissible draws of the slots still
    pending (the time sampler is always called with the batch size, so a slot's draw keeps its place:
    iMF's flow-matching prefix stays a prefix); rounds go on until no slot is pending. One generator
    (`seed`) drives everything, so `state_dict` is its state and `load_state_dict` resumes the stream
    bitwise. Each rank runs its own, seeded seed + rank, as the uniform stream does. Raises if a slot is
    still pending after MAX_ROUNDS rounds: a dataset whose images the time sampler's draws (nearly) never admit."""

    def __init__(self, threshold: Tensor, batch_size: int, times: Callable[[int, torch.Generator], tuple[Tensor, Tensor]],
                 seed: int):
        if len(threshold) == 0:
            raise ValueError("no images to sample")
        self.threshold = threshold.detach().cpu()
        self.batch_size, self.times = batch_size, times
        self.gen = torch.Generator().manual_seed(seed)

    def __iter__(self):
        return self

    def __next__(self) -> tuple[Tensor, Tensor, Tensor]:
        n = self.batch_size
        index, t, r = torch.empty(n, dtype=torch.long), torch.empty(n), torch.empty(n)
        pending = torch.ones(n, dtype=torch.bool)
        for _ in range(MAX_ROUNDS):
            idx = torch.randint(len(self.threshold), (n,), generator=self.gen)
            ti, ri = self.times(n, self.gen)
            take = pending & (self.threshold[idx] < ti)
            index[take], t[take], r[take] = idx[take], ti[take], ri[take]
            pending &= ~take
            if not pending.any():
                return index, t, r
        raise ValueError(f"{int(pending.sum())} of {n} slots found no admissible (image, t) pair in {MAX_ROUNDS} rounds: "
                         f"the time sampler (nearly) never exceeds the images' thresholds (min {self.threshold.min():.3f})")

    def state_dict(self) -> dict:
        return {"gen": self.gen.get_state()}

    def load_state_dict(self, state: dict):
        self.gen.set_state(state["gen"].cpu())  # a checkpoint loaded with map_location moves it to the GPU


PHANTOM_SEED = 1 << 40  # added to a rank's seed for `PhantomNoisy`'s own generator: not a seed the samplers or `reference` use


class PhantomNoisy:
    """The time-matched clean control ("phantom noisy" sampling, `data.phantom_noisy` in src/nrfm/training.py): wraps a
    `TimeFirstSampler` or `RejectionSampler` built on the full training set's levels, `noisy` marking its noisy
    images, and yields that sampler's stream with every noisy image swapped for a uniformly random clean one. The
    wrapped sampler is called as it is, on the same thresholds and seed as the run that trains the noisy images,
    so its (index, t, r), its accept/redraw decisions included, are that run's, and the swap keeps t and r. Yields
    `(position, t, r)`, `position` into the clean images alone (`data[~noisy]`), so a stream built on it can reach
    no noisy pixel; a clean image keeps its own position. The swap draws from its own generator (`seed`, offset by
    PHANTOM_SEED), so the wrapped sampler's stream stays bitwise the noisy run's; both states are checkpointed."""

    def __init__(self, sampler: TimeFirstSampler | RejectionSampler, noisy: Tensor, seed: int):
        self.sampler, self.noisy = sampler, noisy.detach().cpu()
        clean = torch.nonzero(~self.noisy).squeeze(1)
        if len(clean) == 0:
            raise ValueError("no clean images to stand in for the noisy ones")
        self.n_clean = len(clean)
        self.position = torch.full((len(self.noisy),), -1, dtype=torch.long)  # full-set index -> position among the clean
        self.position[clean] = torch.arange(self.n_clean)
        self.gen = torch.Generator().manual_seed(seed + PHANTOM_SEED)

    def __iter__(self):
        return self

    def __next__(self) -> tuple[Tensor, Tensor, Tensor]:
        index, t, r = next(self.sampler)
        swap = self.noisy[index]
        position = self.position[index]
        position[swap] = torch.randint(self.n_clean, (int(swap.sum()),), generator=self.gen)
        assert (position >= 0).all(), "a noisy image reached the phantom stream"  # every slot is now a clean image
        return position, t, r

    def state_dict(self) -> dict:
        return {"sampler": self.sampler.state_dict(), "gen": self.gen.get_state()}

    def load_state_dict(self, state: dict):
        self.sampler.load_state_dict(state["sampler"])
        self.gen.set_state(state["gen"].cpu())


def timed_batches(data: Batch, sampler: TimeFirstSampler | RejectionSampler | PhantomNoisy):
    """Infinite stream of a sampler's minibatches from an in-memory dataset, each carrying its times."""
    for index, t, r in sampler:
        yield replace(data[index.to(data.x.device)], t=t.to(data.x.device), r=r.to(data.x.device))
