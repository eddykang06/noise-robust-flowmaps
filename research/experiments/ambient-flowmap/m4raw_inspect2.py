"""M4Raw noise follow-up on one examination: (1) noise power along FE in background columns (readout
filter roll-off?), (2) coil covariance Psi from a background mask, (3) what differs between repetitions:
complex difference, after a per-slice per-coil complex scalar alignment, and magnitude (RSS) only,
each as brain / background power, (4) adjacent-pixel noise correlation along PE and FE in whitened
background, zero-filled 256 vs acquired-lines-only reconstruction, and after a centre 192x192 crop.
Usage: python m4raw_inspect2.py <release root> <scan_id>."""
import sys
from pathlib import Path

import h5py
import numpy as np

root, scan = Path(sys.argv[1]), sys.argv[2]
ifft = lambda k, axes: np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(k, axes=axes), axes=axes, norm="ortho"), axes=axes)


def corr(x, axis):
    a, b = np.moveaxis(x, axis, -1)[..., :-1], np.moveaxis(x, axis, -1)[..., 1:]
    return np.real(np.vdot(a, b)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)


for seq in ["T1", "T2", "FLAIR"]:
    files = sorted(root.glob(f"multicoil_train/{scan}_{seq}0*.h5"))
    k = np.stack([h5py.File(f)["kspace"][()] for f in files])           # [rep, slice, coil, FE, PE]
    acq = np.flatnonzero(np.abs(k).sum((0, 1, 2, 3)) > 0)
    full = ifft(k, (-2, -1))                                             # zero-filled, 256 x 256
    img = ifft(k[..., acq], (-2, -1))                                   # acquired lines only, 256 x n_acq
    rss = np.sqrt((np.abs(img.mean(0)) ** 2).sum(1))                     # [slice, FE, PE]
    smooth = rss.copy()
    for ax in (-1, -2):                                                  # 9-pixel box filter, then threshold
        smooth = sum(np.roll(smooth, d, ax) for d in range(-4, 5)) / 9
    bg = smooth < 3 * np.median(smooth[smooth < np.percentile(smooth, 20)])
    for _ in range(4):                                                   # erode: away from the head
        bg &= np.roll(bg, 1, -1) & np.roll(bg, -1, -1) & np.roll(bg, 1, -2) & np.roll(bg, -1, -2)
    print("  background fraction by FE band of 16:", np.round([bg[:, f:f + 16].mean() for f in range(0, 256, 16)], 2))
    print(f"== {seq}: reps {len(k)}, acquired PE {acq.min()}..{acq.max()} ({len(acq)}), background pixels {bg.mean():.1%}")
    one = img[0]                                                         # [slice, coil, FE, PE]
    prof = [np.mean(np.abs(one[:, :, f:f + 16][np.broadcast_to(bg[:, None, f:f + 16], one[:, :, f:f + 16].shape)]) ** 2)
            for f in range(0, 256, 16)]
    print("  background noise power by FE band of 16:", np.round(prof, 2))
    n = one.transpose(1, 0, 2, 3)[:, bg]                                 # [coil, pixels]
    psi = n @ n.conj().T / n.shape[1]
    print("  Psi (background, acquired-lines recon): diag", np.round(np.diag(psi).real, 2), "max |corr|",
          np.round((np.abs(psi) / np.sqrt(np.outer(np.diag(psi).real, np.diag(psi).real)))[~np.eye(4, dtype=bool)].max(), 3))
    for r in range(1, len(k)):
        nr = img[r].transpose(1, 0, 2, 3)[:, bg]
        print(f"  Psi diag, rep {r + 1}:", np.round(np.diag(nr @ nr.conj().T / nr.shape[1]).real, 2))
    W = np.linalg.inv(np.linalg.cholesky(psi))
    w = np.einsum("ij,sjfp->sifp", W, one)
    nw = w.transpose(1, 0, 2, 3)[:, bg]
    print("  whitened background covariance max |C - I|", np.round(np.abs(nw @ nw.conj().T / nw.shape[1] - np.eye(4)).max(), 3),
          "| real/imag var", np.round(nw.real.var(), 3), np.round(nw.imag.var(), 3))
    wf = np.einsum("ij,sjfp->sifp", W, full[0])
    bgf_full = np.sqrt((np.abs(full.mean(0)) ** 2).sum(1)) < np.percentile(np.sqrt((np.abs(full.mean(0)) ** 2).sum(1)), 35)
    for name, x, m in [("zero-filled 256x256", wf, bgf_full), ("acquired lines", w, bg)]:
        z = np.where(m[:, None], x, 0)
        print(f"  adjacent-pixel noise corr, {name}: along PE {corr(z, -1):.3f}, along FE {corr(z, -2):.3f}")
    c0, c1 = (256 - 192) // 2, (len(acq) - 192) // 2
    crop, mcrop = w[..., c0:c0 + 192, c1:c1 + 192], bg[..., c0:c0 + 192, c1:c1 + 192]
    z = np.where(mcrop[:, None], crop, 0)
    print(f"  centre 192x192 crop: background {mcrop.mean():.1%}, corr along PE {corr(z, -1):.3f}, FE {corr(z, -2):.3f}")
    brain = rss > np.percentile(rss, 70)
    for r in range(1, len(k)):
        d = img[0] - img[r]
        a = np.einsum("scfp,scfp->sc", img[r].conj(), img[0]) / np.einsum("scfp,scfp->sc", img[r].conj(), img[r])
        da = img[0] - a[..., None, None] * img[r]
        dm = np.sqrt((np.abs(img[0]) ** 2).sum(1)) - np.sqrt((np.abs(img[r]) ** 2).sum(1))
        ratio = lambda p: p[brain].mean() / p[bg].mean()
        print(f"  rep 1 vs {r + 1}: brain/background power: complex {ratio((np.abs(d) ** 2).sum(1)):.2f}, "
              f"after per-slice-coil complex scale {ratio((np.abs(da) ** 2).sum(1)):.2f}, magnitude {ratio(dm ** 2):.2f}; "
              f"|scale| {np.abs(a).mean():.3f}, phase {np.degrees(np.angle(a)).mean():.1f}±{np.degrees(np.angle(a)).std():.1f} deg")
