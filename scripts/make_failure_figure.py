#!/usr/bin/env python3
"""
make_failure_figure.py — Failure-mode analysis figure for the micro-PCCT
mouse cerebrovascular segmentation paper.

Three failure modes of the main model (VesselSpec-3ch, pred_v2_3ch_3ep):
  A. small-branch miss      — FN clusters on thin GT vessels (small EDT radius)
  B. vessel break           — localized FN segment interrupting a predicted
                              vessel (GT skeleton FN with pred on both sides)
  C. peri-skull false alarm — FP clusters inside the skull-adjacent ROI
                              (total_with_Ca > -999 & total_no_Ca <= -999)

For every mode, up to 3 representative 3D locations are found automatically
(connected components + distance transforms), an axial slice through each
location is cropped, and a multi-panel figure is rendered:
  rows = failure modes, columns =
  [Total image | GT overlay | Pred overlay | Error map | Zero-shot | nnU-Net]
Error map colors: TP = lime/green, FN = red, FP = blue.

Outputs (under --outdir):
  failure_modes_main.png   3-row figure (best location per mode), 300 dpi
  failure_modes_supp.png   all candidate locations (up to 3 per mode)
  failure_mode_locations.json  voxel coords + crop boxes + rationale
  README.md                human-readable summary for caption writing

Usage:
  python make_failure_figure.py --mouse mouse_07
  python make_failure_figure.py --mouse mouse_10 --outdir .../failure_modes_10
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.patches import Patch
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

DATASET = Path("/data/home/siyihuang/Seg-vessel/Dataset")

# Display window (HU) for the total image: vessels ~500-2600 HU.
HU_LO, HU_HI = -100.0, 2600.0
VOX_MM = 0.02292  # isotropic voxel size (mm), from the NIfTI affine

COLORS = {
    "gt": (0.10, 0.90, 0.10),   # green
    "pred": (1.00, 0.55, 0.00),  # orange
    "tp": (0.55, 0.90, 0.10),   # yellow-green
    "fn": (1.00, 0.10, 0.10),   # red
    "fp": (0.15, 0.45, 1.00),   # blue
}

MODE_TITLES = {
    "small_branch": "A. Small-branch miss (FN)",
    "break": "B. Vessel break (local FN)",
    "peri_skull_fp": "C. Peri-skull false alarm (FP)",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load(path):
    return np.asanyarray(nib.load(str(path)).dataobj)


def load_case(mouse):
    ev = DATASET / "eval_v2" / mouse
    imgs = {
        "total": load(ev / "images" / "total.nii.gz").astype(np.float32),
        "gt": load(ev / "masks" / f"{mouse}.nii.gz") > 0,
        "pred": load(ev / "pred_v2_3ch_3ep" / f"{mouse}_pred.nii.gz") > 0,
        "zeroshot": load(ev / "pred_zeroshot" / "total_pred.nii.gz") > 0,
        "nnunet": load(DATASET / "nnUNet_results" / "pred_901_eval"
                       / f"{mouse}_pred.nii.gz") > 0,
        "wc": load(DATASET / "5-Vessel-microPCCT-all-siyi" / "imagesTr" / mouse
                   / "total_with_Ca_clip.nii.gz").astype(np.float32),
        "nc": load(DATASET / "5-Vessel-microPCCT-all-siyi" / "imagesTr" / mouse
                   / "total_no_Ca_clip.nii.gz").astype(np.float32),
    }
    shapes = {v.shape for v in imgs.values()}
    assert len(shapes) == 1, f"shape mismatch: {shapes}"
    return imgs


# ---------------------------------------------------------------------------
# Candidate localization
# ---------------------------------------------------------------------------

STRUCT = ndi.generate_binary_structure(3, 3)  # 26-connectivity


def _label(mask):
    lab, n = ndi.label(mask, structure=STRUCT)
    return lab, n


def _iter_components(lab, n):
    """Yield (label_id, cc_bool_cropped, global_offset) using bbox slicing —
    avoids one full-volume `lab == i` scan per component."""
    for i, bbox in enumerate(ndi.find_objects(lab), start=1):
        if bbox is None:
            continue
        cc = lab[bbox] == i
        offset = [s.start for s in bbox]
        yield i, bbox, cc, offset


def _center_of(cc, offset):
    local = ndi.center_of_mass(cc)
    return tuple(l + o for l, o in zip(local, offset))


def _spread_picks(cands, k, min_dist=80):
    """Greedy selection enforcing 3D spread between picked clusters."""
    picks = []
    for c in cands:
        ctr = np.array(c["center"])
        if all(np.linalg.norm(ctr - np.array(p["center"])) >= min_dist
               for p in picks):
            picks.append(c)
        if len(picks) == k:
            break
    return picks


def _border_ok(center, shape, margin=90):
    return all(margin <= center[a] < shape[a] - margin for a in range(3))


def _mk_cand(cc, off, shape, extra, min_slice_vx=6, weight=None):
    """Build a candidate dict anchored on the component's best axial slice.
    `weight` (same shape as cc) re-weights the per-slice argmax, e.g. GT
    skeleton voxels for anchoring a break on the interrupted centerline."""
    scored = cc & weight if weight is not None else cc
    per_z = scored.sum(axis=(0, 1))
    zl = int(np.argmax(per_z))
    if int(per_z[zl]) < min_slice_vx:
        return None
    slc = cc[:, :, zl]
    ci, cj = ndi.center_of_mass(slc)
    ci, cj = off[0] + ci, off[1] + cj
    if not (90 <= ci < shape[0] - 90 and 90 <= cj < shape[1] - 90):
        return None
    cand = {"center": [float(ci), float(cj), float(off[2] + zl)],
            "slice_z": off[2] + zl,
            "slice_vx": int(per_z[zl]),
            "slice_area_vx": int(slc.sum())}
    cand.update(extra)
    return cand


def find_small_branch_fn(gt, pred, skull_roi, k=3):
    """FN clusters on thin GT vessels (small local radius via EDT).
    Moderate-size clusters only, so a whole missed branch fits the crop."""
    edt = ndi.distance_transform_edt(gt)
    thin = gt & (edt <= 1.5)
    fn = gt & ~pred
    mask = fn & thin & ~skull_roi
    lab, n = _label(mask)
    cands = []
    for i, bbox, cc, off in _iter_components(lab, n):
        size = int(cc.sum())
        if not (100 <= size <= 8000):
            continue
        r = float(edt[bbox][cc].mean())
        cand = _mk_cand(cc, off, gt.shape, {
            "size": size,
            "mean_edt": r,
            "reason": (f"FN cluster of {size} vx on thin GT branch "
                       f"(mean local radius {r:.2f} vx, outside skull ROI)"),
        })
        if not cand:
            continue
        # branch-likeness on the anchor slice: long 2D skeleton, thin area
        zl = cand["slice_z"] - off[2]
        slc2d = cc[:, :, zl]
        l2 = int(skeletonize(slc2d).sum())
        a2 = int(slc2d.sum())
        elong = l2 / max(np.sqrt(a2), 1.0)
        if l2 < 12 or elong < 0.9:
            continue
        cand["skel_len_2d"] = l2
        cand["elongation"] = round(float(elong), 2)
        cands.append(cand)
    cands.sort(key=lambda c: -c["skel_len_2d"])
    return _spread_picks(cands, k)


def skeletonize_2dstack(mask):
    """Per-slice 2D skeleton (repo convention, calc_skull_metrics.py)."""
    skel = np.zeros_like(mask, dtype=bool)
    for z in range(mask.shape[2]):
        if mask[:, :, z].any():
            skel[:, :, z] = skeletonize(mask[:, :, z])
    return skel


def find_breaks(gt, pred, skull_roi, k=3):
    """Localized FN segments that interrupt an otherwise-predicted vessel:
    FN connected component that (1) contains GT-skeleton voxels and
    (2) touches >=2 distinct predicted components in its dilation ring."""
    fn = gt & ~pred & ~skull_roi
    skel = skeletonize_2dstack(gt)
    lab, n = _label(fn)
    pred_lab, _ = _label(pred)
    cands = []
    for i, bbox, cc, off in _iter_components(lab, n):
        size = int(cc.sum())
        if not (6 <= size <= 200):
            continue
        n_skel = int((cc & skel[bbox]).sum())
        if n_skel < 3:
            continue
        ring = ndi.binary_dilation(cc, iterations=4) & ~cc
        ring_lab = pred_lab[bbox]
        touched = np.unique(ring_lab[ring & (ring_lab > 0)])
        if len(touched) < 2:  # need pred on both sides -> true break
            continue
        cand = _mk_cand(cc, off, gt.shape, {
            "size": size,
            "n_skel_fn": n_skel,
            "reason": (f"local FN segment of {size} vx ({n_skel} GT-skeleton "
                       f"vx) bridging {len(touched)} predicted components "
                       f"-> continuity break"),
        }, min_slice_vx=3, weight=skel[bbox])
        if cand:
            # pred context in the crop box
            z, ci, cj = cand["slice_z"], cand["center"][0], cand["center"][1]
            i0, j0 = int(ci) - 60, int(cj) - 60
            ctx = pred[i0:i0 + 120, j0:j0 + 120, z]
            n_ctx = int(ctx.sum())
            if n_ctx < 100:
                continue
            cand["pred_ctx_vx"] = n_ctx
            cands.append(cand)
    cands.sort(key=lambda c: (-c["slice_vx"], -c["pred_ctx_vx"]))
    return _spread_picks(cands, k)


def find_peri_skull_fp(gt, pred, skull_roi, k=3):
    """FP clusters inside the skull-adjacent ROI."""
    fp = pred & ~gt & skull_roi
    lab, n = _label(fp)
    cands = []
    for i, bbox, cc, off in _iter_components(lab, n):
        size = int(cc.sum())
        if not (100 <= size <= 10000):
            continue
        cand = _mk_cand(cc, off, gt.shape, {
            "size": size,
            "reason": (f"FP cluster of {size} vx inside skull-adjacent ROI "
                       f"(with_Ca>-999 & no_Ca<=-999)"),
        })
        if cand:
            cands.append(cand)
    cands.sort(key=lambda c: -c["slice_vx"])
    return _spread_picks(cands, k)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def windowed(img2d):
    return np.clip((img2d - HU_LO) / (HU_HI - HU_LO), 0.0, 1.0)


def overlay(ax, img2d, masks_colors_alphas):
    ax.imshow(windowed(img2d), cmap="gray", interpolation="nearest")
    for m, c, a in masks_colors_alphas:
        if m is None or not m.any():
            continue
        rgba = np.zeros((*m.shape, 4), dtype=np.float32)
        rgba[m] = (*c, a)
        ax.imshow(rgba, interpolation="nearest")


def add_scalebar(ax, length_mm=1.0):
    import matplotlib.patheffects as pe
    n = length_mm / VOX_MM
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())  # imshow: y1 is the visual bottom edge
    xs = [x1 - 8 - n, x1 - 8]
    ys = [y1 - 10, y1 - 10]
    ax.plot(xs, ys, color="k", lw=4.5, solid_capstyle="butt")
    ax.plot(xs, ys, color="w", lw=2.0, solid_capstyle="butt")
    ax.text(x1 - 8 - n / 2, y1 - 18, f"{length_mm:g} mm", color="w",
            ha="center", va="bottom", fontsize=7,
            path_effects=[pe.withStroke(linewidth=2, foreground="k")])


def crop_box(center, half, shape):
    i, j = int(round(center[0])), int(round(center[1]))
    i0 = int(np.clip(i - half, 0, shape[0] - 2 * half))
    j0 = int(np.clip(j - half, 0, shape[1] - 2 * half))
    return i0, i0 + 2 * half, j0, j0 + 2 * half


def render_row(axes, imgs, cand, half, mode):
    i0, i1, j0, j1 = crop_box(cand["center"], half, imgs["gt"].shape)
    z = int(round(cand["center"][2]))
    sl = np.s_[i0:i1, j0:j1, z]

    def S(a):
        return a[sl]

    total = S(imgs["total"])
    gt, pr = S(imgs["gt"]), S(imgs["pred"])
    zs, nn = S(imgs["zeroshot"]), S(imgs["nnunet"])

    overlay(axes[0], total, [])
    add_scalebar(axes[0])
    overlay(axes[1], total, [(gt, COLORS["gt"], 0.55)])
    overlay(axes[2], total, [(pr, COLORS["pred"], 0.55)])
    overlay(axes[3], total, [
        (gt & pr, COLORS["tp"], 0.55),
        (gt & ~pr, COLORS["fn"], 0.80),
        (~gt & pr, COLORS["fp"], 0.80),
    ])
    # comparison columns: same error convention for zero-shot / nnU-Net
    for ax, other in ((axes[4], zs), (axes[5], nn)):
        overlay(ax, total, [
            (gt & other, COLORS["tp"], 0.55),
            (gt & ~other, COLORS["fn"], 0.80),
            (~gt & other, COLORS["fp"], 0.80),
        ])
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    return {"slice_z": z, "crop_x": [i0, i1], "crop_y": [j0, j1]}


def per_model_stats(imgs, cand, mode, half):
    """Error-voxel counts of each model inside the crop, for the caption."""
    i0, i1, j0, j1 = crop_box(cand["center"], half, imgs["gt"].shape)
    z = int(round(cand["center"][2]))
    box = np.zeros(imgs["gt"].shape, dtype=bool)
    box[i0:i1, j0:j1, max(0, z - 2):z + 3] = True
    gt = imgs["gt"] & box
    stats = {}
    for name in ("pred", "zeroshot", "nnunet"):
        p = imgs[name] & box
        stats[name] = {"fn_vx": int((gt & ~p).sum()),
                       "fp_vx": int((~gt & p).sum())}
    return stats


def build_figure(rows, col_titles, out_png, figtitle=None):
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 6, figsize=(13.2, 2.25 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    for r, (mode, imgs, cand, half) in enumerate(rows):
        crop = render_row(axes[r], imgs, cand, half, mode)
        cand.update(crop)
        cand["per_model_crop_stats"] = per_model_stats(imgs, cand, mode, half)
        axes[r, 0].set_ylabel(MODE_TITLES[mode], fontsize=10, rotation=90,
                              labelpad=8)
    for c, t in enumerate(col_titles):
        axes[0, c].set_title(t, fontsize=10)
    if figtitle:
        fig.suptitle(figtitle, fontsize=12)
    legend = [
        Patch(facecolor=COLORS["gt"], label="GT"),
        Patch(facecolor=COLORS["pred"], label="Prediction"),
        Patch(facecolor=COLORS["tp"], label="TP"),
        Patch(facecolor=COLORS["fn"], label="FN"),
        Patch(facecolor=COLORS["fp"], label="FP"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=9,
               frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 0.965 if figtitle else 1.0))
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"saved {out_png}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mouse", default="mouse_07")
    ap.add_argument("--outdir",
                    default="/data/home/siyihuang/Seg-vessel/micro-pcct/docs/figures/failure_modes")
    ap.add_argument("--per-mode", type=int, default=3)
    args = ap.parse_args()

    # per-mode crop half-size (voxels): tighter zoom for localized defects
    crop_half = {"small_branch": 70, "break": 55, "peri_skull_fp": 85}

    outdir = Path(args.outdir) / args.mouse
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.mouse} ...")
    imgs = load_case(args.mouse)
    skull_roi = (imgs["wc"] > -999) & (imgs["nc"] <= -999)
    print(f"  skull ROI: {int(skull_roi.sum())} vx")

    finders = {
        "small_branch": lambda: find_small_branch_fn(
            imgs["gt"], imgs["pred"], skull_roi, args.per_mode),
        "break": lambda: find_breaks(
            imgs["gt"], imgs["pred"], skull_roi, args.per_mode),
        "peri_skull_fp": lambda: find_peri_skull_fp(
            imgs["gt"], imgs["pred"], skull_roi, args.per_mode),
    }
    picks = {m: f() for m, f in finders.items()}
    for m, ps in picks.items():
        print(f"  {m}: {len(ps)} candidates "
              f"{[ (p['size'], [round(c,1) for c in p['center']]) for p in ps ]}")
        if not ps:
            raise SystemExit(f"no candidates found for mode {m}")

    col_titles = ["Total", "GT", "VesselSpec-3ch", "Error map",
                  "Zero-shot", "nnU-Net (2ch)"]

    # main figure: best (first) location per mode
    main_rows = [(m, imgs, picks[m][0], crop_half[m]) for m in
                 ("small_branch", "break", "peri_skull_fp")]
    build_figure(main_rows, col_titles, outdir / "failure_modes_main.png",
                 figtitle=f"Failure modes of VesselSpec-3ch ({args.mouse})")

    # supplementary figure: every candidate location
    supp_rows = [(m, imgs, c, crop_half[m])
                 for m in ("small_branch", "break", "peri_skull_fp")
                 for c in picks[m]]
    if len(supp_rows) > len(main_rows):
        build_figure(supp_rows, col_titles,
                     outdir / "failure_modes_supp.png",
                     figtitle=f"All candidate locations ({args.mouse})")

    # JSON + README
    record = {
        "mouse": args.mouse,
        "voxel_size_mm": VOX_MM,
        "hu_window": [HU_LO, HU_HI],
        "crop_half_vx": crop_half,
        "skull_roi": "(total_with_Ca > -999) & (total_no_Ca <= -999)",
        "columns": col_titles,
        "error_map_colors": {"TP": "yellow-green", "FN": "red", "FP": "blue"},
        "modes": {m: picks[m] for m in picks},
    }
    with open(outdir / "failure_mode_locations.json", "w") as f:
        json.dump(record, f, indent=2)

    lines = [
        f"# Failure-mode figure — {args.mouse}",
        "",
        f"- Main figure: `failure_modes_main.png` (3 rows x 6 cols, 300 dpi).",
        f"- Supplementary: `failure_modes_supp.png` (all candidate crops).",
        f"- Crop metadata: `failure_mode_locations.json`.",
        f"- Axial slice = axis-2 index `slice_z`; crop box = "
        f"`crop_x` x `crop_y` (voxel indices, axis-0/axis-1).",
        f"- HU window: [{HU_LO:g}, {HU_HI:g}]; scale bar = 1 mm "
        f"(voxel {VOX_MM} mm).",
        "- Error-map colors: TP yellow-green, FN red, FP blue.",
        "",
        "## Selected locations",
    ]
    for m in ("small_branch", "break", "peri_skull_fp"):
        lines.append(f"\n### {MODE_TITLES[m]}")
        for rank, c in enumerate(picks[m]):
            ctr = [round(v, 1) for v in c["center"]]
            used = " (MAIN FIGURE)" if rank == 0 else ""
            lines.append(
                f"- #{rank + 1}{used}: center (i,j,k)={ctr}, "
                f"slice z={c.get('slice_z')}, crop x={c.get('crop_x')}, "
                f"y={c.get('crop_y')} — {c['reason']}")
            st = c.get("per_model_crop_stats", {})
            if st:
                lines.append(
                    f"  - crop-region errors — VesselSpec-3ch: "
                    f"FN={st['pred']['fn_vx']}/FP={st['pred']['fp_vx']} vx; "
                    f"zero-shot: FN={st['zeroshot']['fn_vx']}/"
                    f"FP={st['zeroshot']['fp_vx']} vx; nnU-Net: "
                    f"FN={st['nnunet']['fn_vx']}/FP={st['nnunet']['fp_vx']} vx")
    with open(outdir / "README.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {outdir / 'failure_mode_locations.json'} and README.md")


if __name__ == "__main__":
    main()
