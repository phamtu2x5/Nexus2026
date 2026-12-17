"""Generate publication-grade 45-epoch training curve & per-class ablation figure
combining Stage 1 (nexus_colab_results), Stage 2 (ep 1-20), and Stage 2B (ep 21-45).
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/phamvantu/Downloads/Nexus")
S1_DIR = ROOT / "nexus_colab_results"
S2_DIR = ROOT / "nexus_stage2_results"
S2B_DIR = ROOT / "nexus_stage2b_results"
FIG_DIR = ROOT / "nexus_round2/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

s1 = json.loads((S1_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
s2b = json.loads((S2B_DIR / "stage2b_summary.json").read_text(encoding="utf-8"))

# Stitch full 45-epoch curve (Stage 2 ep 1..20 + Stage 2B ep 21..45)
epochs, map50s, precs, recs = [], [], [], []
for offset, csv_path in [(0, S2_DIR / "results.csv"), (20, S2B_DIR / "results.csv")]:
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): v.strip() for k, v in row.items()}
            epochs.append(offset + int(float(row["epoch"])))
            map50s.append(float(row["metrics/mAP50(B)"]))
            precs.append(float(row["metrics/precision(B)"]))
            recs.append(float(row["metrics/recall(B)"]))

s1_map = {r["Class"]: r["mAP@0.50"] for r in s1["metrics"]}
s2b_std = {r["Class"]: r["mAP@0.50"] for r in s2b["stage2b_std"]}
s2b_tta = {r["Class"]: r["mAP@0.50"] for r in s2b["stage2b_tta"]}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2})
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15), dpi=220)

# Left: 45-epoch convergence curve
axes[0].plot(epochs, map50s, color="#2563eb", marker="o", markersize=3.2, linewidth=2.0,
             label="Stage 2/2B mAP@0.50 (YOLO11m @ 960)")
axes[0].plot(epochs, precs, color="#16a34a", linestyle="--", linewidth=1.35, label="Precision")
axes[0].plot(epochs, recs, color="#f97316", linestyle=":", linewidth=1.55, label="Recall")
axes[0].axvline(20.5, color="#94a3b8", linestyle="--", linewidth=1.0, label="Stage 2B Fine-Tune Start (Ep 21)")
axes[0].axhline(s1_map["ALL (Macro)"], color="#64748b", linestyle="-.", linewidth=1.3,
                label=f"Stage 1 Multi-Country Baseline ({s1_map['ALL (Macro)']:.3f})")
axes[0].scatter([epochs[-1]], [s2b_tta["ALL (Macro)"]], color="#dc2626", marker="*", s=150, zorder=6,
                label=f"Stage 2B + TTA ({s2b_tta['ALL (Macro)']:.4f})")
axes[0].set_title("UAV-Domain Convergence (China_Drone, 45 Epochs Total)")
axes[0].set_xlabel("Cumulative Training Epoch")
axes[0].set_ylabel("Validation Metric")
axes[0].set_xlim(1, epochs[-1] + 1.5)
axes[0].set_ylim(0, 0.85)
axes[0].grid(True, linestyle="--", alpha=0.35)
axes[0].legend(loc="lower right", fontsize=7.2, framealpha=0.92)

# Right: Per-class mAP@0.50 grouped bars
cls_keys = ["longitudinal_crack", "transverse_crack", "pothole", "ALL (Macro)"]
cls_labels = ["Longitudinal\nCrack (D00)", "Transverse\nCrack (D10)", "Pothole\n(D40)", "ALL\n(Macro)"]
x = np.arange(len(cls_keys))
w = 0.25

v1 = [s1_map[k] for k in cls_keys]
v2 = [s2b_std[k] for k in cls_keys]
v3 = [s2b_tta[k] for k in cls_keys]

b1 = axes[1].bar(x - w, v1, width=w, color="#94a3b8", label="Stage 1: YOLO11s @ 640 (Multi-Country)")
b2 = axes[1].bar(x, v2, width=w, color="#3b82f6", label="Stage 2B: YOLO11m @ 960 (45 Ep, UAV)")
b3 = axes[1].bar(x + w, v3, width=w, color="#15803d", label="Stage 2B + TTA (45 Ep, UAV)")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.3, fontweight="bold")

axes[1].set_title("Per-Class mAP@0.50 (Strict Unbiased Validation Splits)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(cls_labels, fontsize=8.3)
axes[1].set_ylabel("mAP@0.50")
axes[1].set_ylim(0, 0.90)
axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)
axes[1].legend(loc="upper left", fontsize=7.3, framealpha=0.92)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig5_detector_results.png", dpi=220)
plt.close(fig)

shutil.copy2(S2B_DIR / "val_batch0_pred.jpg", FIG_DIR / "fig6_uav_predictions.jpg")
print("Updated fig5_detector_results.png (45 epochs) and fig6_uav_predictions.jpg (Stage 2B)")
