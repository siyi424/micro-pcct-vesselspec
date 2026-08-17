#!/usr/bin/env python3
"""
run_skull_metrics_batch.py — 批量补跑颅骨旁 ROI 指标并落盘

背景：calc_skull_metrics.py 只 print 不存盘，2026-07-31 定稿表中颅骨旁数字无文件支撑。
本脚本对主表全部模型 × mouse_07/10 补跑颅骨旁 Dice/clDice，结果写入各 pred 目录的
metrics_skull.json（已存在则跳过，幂等可重跑）。

用法：
    python scripts/run_skull_metrics_batch.py [--workers 8]
"""

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).parent
DATASET = Path("/data/home/siyihuang/Seg-vessel/Dataset")
PKG = DATASET / "5-Vessel-microPCCT-all-siyi"

# 主表全部行（vesselFM 系）——相对 eval_v2/mouse_XX/ 的 pred 目录名
VESSELFM_PREDS = [
    "pred_zeroshot",
    "pred_v2_1ch_total", "pred_v2_1ch_total_3ep",
    "pred_v2_1ch_iodine", "pred_v2_1ch_iodine_3ep",
    "pred_v2_2ch", "pred_v2_2ch_3ep",
    "pred_v2_2ch_scratch", "pred_v2_3ch_scratch",
    "pred_v2_3ch", "pred_v2_3ch_3ep",
    "pred_v2_3ch_3ep_tta",
]
# nnU-Net 基线——相对 nnUNet_results/ 的目录名
# （901 定稿表用 pred_901_eval；902 定稿表数字更接近 pred_902_eval(TTA)，两个都存）
NNUNET_PREDS = ["pred_901_eval", "pred_902_eval", "pred_902_eval_noTTA"]

MICE = ["mouse_07", "mouse_10"]
PAT = re.compile(r"skull-adjacent Dice: ([\d.]+)\s+clDice: ([\d.]+)")


def build_jobs():
    jobs = []
    for mouse in MICE:
        gt = DATASET / "eval_v2" / mouse / "masks" / f"{mouse}.nii.gz"
        wc = PKG / "imagesTr" / mouse / "total_with_Ca_clip.nii.gz"
        nc = PKG / "imagesTr" / mouse / "total_no_Ca_clip.nii.gz"
        for name in VESSELFM_PREDS:
            d = DATASET / "eval_v2" / mouse / name
            preds = list(d.glob("*pred*.nii.gz"))
            if len(preds) != 1:
                print(f"[skip] {d}: 找到 {len(preds)} 个 pred 文件", flush=True)
                continue
            jobs.append((d, preds[0], gt, wc, nc))
        for name in NNUNET_PREDS:
            d = DATASET / "nnUNet_results" / name
            pred = d / f"{mouse}_pred.nii.gz"
            if pred.exists():
                # nnU-Net 目录含两只鼠的 pred，输出按鼠分文件
                jobs.append((d, pred, gt, wc, nc, f"metrics_skull_{mouse}.json"))
    return jobs


def run_one(job):
    d, pred, gt, wc, nc = job[0], job[1], job[2], job[3], job[4]
    out_name = job[5] if len(job) > 5 else "metrics_skull.json"
    out_json = d / out_name
    if out_json.exists():
        return f"[exists] {out_json.parent.name}"
    cmd = [sys.executable, str(SCRIPTS / "calc_skull_metrics.py"),
           "--pred", str(pred), "--gt", str(gt),
           "--wc", str(wc), "--nc", str(nc), "--skip-tubedice"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return f"[FAIL] {pred.parent.name}/{pred.name}: {r.stderr.strip()[-200:]}"
    m = PAT.search(r.stdout)
    if not m:
        return f"[FAIL] {pred.parent.name}/{pred.name}: 无法解析输出 {r.stdout[-200:]}"
    rec = {
        "prediction": str(pred), "ground_truth": str(gt),
        "roi_definition": "(total_with_Ca > -999) & (total_no_Ca <= -999)",
        "dice": float(m.group(1)), "cldice": float(m.group(2)),
    }
    out_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    return f"[done] {pred.parent.name}/{pred.name}: Dice={rec['dice']:.4f} clDice={rec['cldice']:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    jobs = build_jobs()
    print(f"共 {len(jobs)} 个任务", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for msg in ex.map(run_one, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
