"""Download and preprocess a dataset, or the metric networks, into $NRFM_DATA (default data/).

    python -m scripts.prepare_data mnist                       # digits + the metric classifier (GPU)
    python -m scripts.prepare_data inception                   # FID Inception network
    python -m scripts.prepare_data imagenet-download            # SD-VAE posteriors, 41 GB
    python -m scripts.prepare_data imagenet-assemble --split train   # (and --split val)
    python -m scripts.prepare_data fmd                         # FMD confocal and two-photon, 6.3 GB
    python -m scripts.prepare_data cifar10 [--clean-frac 0.1 --split-seed 42]   # CIFAR-10 + class-stratified split
    python -m scripts.prepare_data hagen                       # Hagen 2021 20x actin, 1.7 GB (GigaDB 100888)

ImageNet comes as precomputed SD-VAE ft-MSE posteriors (iMF's preparation, src/nrfm/datasets/imagenet.py);
ImageNet's terms of use apply.
"""

import argparse
import urllib.request

from nrfm.corrupt import save_split
from nrfm.datasets import cifar10, fmd, hagen, imagenet, mnist, root

INCEPTION = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"  # TorchScript

parser = argparse.ArgumentParser()
parser.add_argument("name", choices=["mnist", "inception", "imagenet-download", "imagenet-assemble", "fmd", "cifar10", "hagen"])
parser.add_argument("--split", choices=["train", "val"])
parser.add_argument("--clean-frac", type=float, default=0.1, help="cifar10: share of each class kept clean")
parser.add_argument("--split-seed", type=int, default=42, help="cifar10: seed of the split")
args = parser.parse_args()

if args.name == "mnist":
    mnist.download()
    print(f"metric classifier test accuracy {mnist.train_classifier():.4f}")
elif args.name == "inception":
    (root() / "weights").mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(INCEPTION, root() / "weights" / "inception-2015-12-05.pt")
elif args.name == "fmd":
    for setup in fmd.IDS:
        if not (root() / "fmd" / "raw" / setup).is_dir():
            fmd.download(setup)
        fmd.assemble(setup)
elif args.name == "cifar10":
    if not (root() / "cifar10" / "train.npz").exists():
        cifar10.download()
    path = root() / "cifar10" / "splits" / f"clean{args.clean_frac:.2f}-seed{args.split_seed}.json"
    if path.exists():
        print(f"{path} exists; kept")
    else:
        save_split(path, cifar10.load("train")[1], args.clean_frac, args.split_seed)
        print(f"wrote {path}")
elif args.name == "hagen":
    hagen.download()
    hagen.assemble()
elif args.name == "imagenet-download":
    imagenet.download()
else:
    imagenet.assemble(args.split)
