"""M4Raw analysis on one training examination: H5 keys and shapes, header fields mentioning noise,
acquired phase-encoding support, the coil noise covariance from repetition differences
(k-space, acquired lines; (k_r - k_s)/sqrt 2 is pure noise if nothing moved) against one from an image
background patch, whitening, and how much signal the repetition differences carry.
Usage: python m4raw_inspect.py <release root> <scan_id>."""
import re
import sys
from pathlib import Path

import h5py
import numpy as np

root, scan = Path(sys.argv[1]), sys.argv[2]
for meta in ["subjects.tsv", "acquisitions.tsv", "T2_manifest.tsv"]:
    lines = (root / "metadata" / meta).read_text().splitlines()
    print(f"{meta}: {len(lines) - 1} rows; columns {lines[0].split(chr(9))}; e.g. {lines[1].split(chr(9))[:8]}")
for seq in ["T1", "T2", "FLAIR"]:
    files = sorted(root.glob(f"multicoil_train/{scan}_{seq}0*.h5"))
    print(f"== {seq}: {[f.name for f in files]}")
    ks = []
    for f in files:
        with h5py.File(f) as h:
            ks.append(h["kspace"][()])
            if f == files[0]:
                print("  keys", {k: (h[k].shape, h[k].dtype) for k in h}, "attrs", dict(h.attrs))
                xml = h["ismrmrd_header"][()].decode() if hasattr(h["ismrmrd_header"][()], "decode") else str(h["ismrmrd_header"][()])
                print("  header noise/bandwidth/coil lines:", [m for m in re.findall(r"<(\w+)>([^<]{0,40})</\1>", xml)
                                                          if re.search(r"oise|andwidth|oil|eceiver|ampl|weld|ime", m[0])][:15])
    k = np.stack(ks)  # [rep, slice, coil, FE, PE]
    support = np.abs(k).sum((0, 1, 2, 3)) > 0
    pe = np.flatnonzero(support)
    print(f"  kspace {k.shape}; acquired PE lines {support.sum()}: {pe.min()}..{pe.max()} (contiguous {np.all(np.diff(pe) == 1)}); "
          f"FE zero columns {(np.abs(k).sum((0,1,2,4)) == 0).sum()}")
    d = (k[0] - k[1])[..., support] / np.sqrt(2)        # [slice, coil, FE, PE_acq]
    noise = d.transpose(1, 0, 2, 3).reshape(4, -1)
    psi = noise @ noise.conj().T / noise.shape[1]
    print("  Psi from rep differences: diag", np.round(np.real(np.diag(psi)), 3), "corr |off-diag| max",
          np.round(np.abs(psi / np.sqrt(np.outer(np.diag(psi), np.diag(psi)).real))[~np.eye(4, dtype=bool)].max(), 3))
    # same from the outer 20% of acquired PE lines and highest FE frequencies (little signal), single repetition
    edge = np.concatenate([k[0][..., :20, :][..., support], k[0][..., -20:, :][..., support]], -2)
    e = edge.transpose(1, 0, 2, 3).reshape(4, -1)
    psi_edge = e @ e.conj().T / e.shape[1]
    print("  Psi from k-space FE edges (rep 1): diag", np.round(np.real(np.diag(psi_edge)), 3))
    # image background: corner patches of each coil image (zero-filled IFFT), rep difference vs rep 1
    img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), axes=(-2, -1), norm="ortho"), axes=(-2, -1))
    corner = img[0][:, :, :24, :24].transpose(1, 0, 2, 3).reshape(4, -1)
    psi_bg = corner @ corner.conj().T / corner.shape[1]
    print("  Psi from image corner 24x24 (rep 1): diag", np.round(np.real(np.diag(psi_bg)), 3),
          f"(x 256/{support.sum()} for zero-filling: {np.round(np.real(np.diag(psi_bg)) * 256 / support.sum(), 3)})")
    L = np.linalg.cholesky(psi)
    w = np.linalg.solve(L, noise)
    print("  whitened rep-difference covariance max |C - I|", np.round(np.abs(w @ w.conj().T / w.shape[1] - np.eye(4)).max(), 4))
    diff_img = (img[0] - img[1]) / np.sqrt(2)
    rss_avg = np.sqrt((np.abs(img.mean(0)) ** 2).sum(1))
    mask = rss_avg > np.percentile(rss_avg, 70)
    ratio = (np.abs(diff_img) ** 2).sum(1)[mask].mean() / (np.abs(diff_img) ** 2).sum(1)[~mask].mean()
    print(f"  rep-difference power, brain / background: {ratio:.3f} (1 = pure noise; >1 = motion or signal change)")
    for r in range(1, len(k)):
        dd = (k[0] - k[r])[..., support] / np.sqrt(2)
        print(f"  rep 1 vs {r+1}: noise power {np.mean(np.abs(dd) ** 2):.4g}; k-space signal power {np.mean(np.abs(k[0][..., support]) ** 2):.4g}")
