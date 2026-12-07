"""True vs generated figures: for the spiral in the plane of the data (src/nrfm/embed.py), for
images as a grid (`image_grid`).

One row per run: the training data (noisy samples in orange), the true
distribution (fresh clean samples), the generated samples at each sampler step
count, and the metrics over training (with the off-plane RMS above 2-D)
against the floor, the score of two independent clean samples.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIM = 3.0  # toys have unit variance per coordinate


def scatter(ax, x, title, color="tab:blue"):
    x = x.cpu()
    ax.scatter(x[:, 0], x[:, 1], s=1, alpha=0.4, color=color, linewidths=0)
    ax.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), aspect="equal", xticks=[], yticks=[], title=title)


def row(axes, run: dict):
    """`run` holds `label`, `data` (Batch), `true` and `generated` ({steps: x})
    samples, `records` (its runs-file records), `metric` and `floor`."""
    name, data, last = run["metric"], run["data"], run["records"][-1]["metrics"]
    noisy = data.sigma > 0
    title = f"training data ({int(noisy.sum())} noisy)"
    scatter(axes[0], data.x[noisy], title, color="tab:orange")
    scatter(axes[0], data.x[~noisy], title)
    scatter(axes[1], run["true"], "true")
    for ax, (steps, x) in zip(axes[2:], run["generated"].items()):
        off = last.get(f"off_plane_rms@{steps}")
        scatter(ax, x, f"generated, {steps}-step\n{name} {last[f'{name}@{steps}']:.3f}"
                + ("" if off is None else f", off-plane {off:.3f}"))
    ax = axes[-1]
    for key in last:
        ax.plot([r["step"] for r in run["records"]], [r["metrics"][key] for r in run["records"]],
                marker="o", label=key)
    ax.axhline(run["floor"], color="gray", linestyle="--", label=f"floor {run['floor']:.3f}")
    ax.set(yscale="log", xlabel="training step", title=name)
    ax.legend(fontsize=7)
    axes[0].set_ylabel(run["label"], fontsize=8)


def save(runs: list[dict], out):
    ncols = 3 + len(runs[0]["generated"])
    fig, axes = plt.subplots(len(runs), ncols, figsize=(3 * ncols, 3.2 * len(runs)), squeeze=False)
    for axes_row, run in zip(axes, runs):
        row(axes_row, run)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def image_grid(true, generated: dict, path, top: str = "true"):
    """uint8 images `[B, 3, H, W]`: a row of true images (labelled `top`), then one row per sampler step
    count (a key that does not start with a digit labels its row as it is)."""
    label = lambda k: k if isinstance(k, str) and not k[:1].isdigit() else f"{k}-step" if k == 1 else f"{k}-steps"
    rows = {top: true, **{label(k): x for k, x in generated.items()}}
    fig, axes = plt.subplots(len(rows), len(true), figsize=(1.2 * len(true), 1.3 * len(rows)), squeeze=False)
    for ax_row, (label, images) in zip(axes, rows.items()):
        for ax, image in zip(ax_row, images.cpu()):
            ax.imshow(image.permute(1, 2, 0).numpy())
            ax.set(xticks=[], yticks=[])
        ax_row[0].set_ylabel(label, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
