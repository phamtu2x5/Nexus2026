# NEXUS 2026 — AI Road-Damage Detection, Geolocation & GIS Mapping (Team UIA · NEXUS2026-B019)

**Project:** *AI-Assisted Road Damage Detection and Mapping with Autonomous UAVs*  
**Track:** Track B — Innovation & Application Track (NEXUS 2026, PTIT)  
**Target Classes (RDD2022):** `0: longitudinal_crack (D00)`, `1: transverse_crack (D10)`, `2: pothole (D40)`

Companion repositories for the physical UAV platform & camera enhancement pipeline:
- UAV Hardware, ArduPilot Firmware & Web GCS: https://github.com/Localhost218/IOT-CV
- OV3660 Camera Profiling & Classic ONNX Enhancer: https://github.com/Localhost218/XLA

---

## 1. 3-Class Road-Damage Detector Results (RDD2022 · NVIDIA L4 GPU)

Trained on official RDD2022 data (`DOI: 10.6084/m9.figshare.21431547`) with mixed-precision AMP and 12 dataloader workers. Stage 2/2B enforces a **strict sequential road-segment split** on `China_Drone` top-down UAV imagery (1,448 train / 317 held-out val) to eliminate overlap data leakage.

| Stage & Configuration | Unbiased Validation Split | Precision | Recall | **mAP@0.50** | mAP@50:95 |
|---|---|---:|---:|---:|---:|
| **Stage 1:** `YOLO11s @ 640` (30 ep, `China_Drone` + `Czech` + `India`) | Multi-country val (862 img) | 0.5784 | 0.4959 | **0.5183** | 0.2401 |
| **Stage 2:** `YOLO11m @ 960` (20 ep, `China_Drone` UAV only) | Sequential UAV val (317 img) | 0.6497 | 0.5448 | **0.6045** | 0.3095 |
| **Stage 2B:** `YOLO11m @ 960` (45 ep total, standard) | Sequential UAV val (317 img) | **0.7461** | 0.6110 | **0.6809** | 0.3735 |
| **Stage 2B + TTA** (`augment=True`, 45 ep) | Sequential UAV val (317 img) | 0.7193 | **0.6824** | **0.7367** (+21.84 pp) | **0.4092** |

### Per-Class Breakdown — Stage 2B + TTA (Zero-Leakage Sequential UAV Val)
| Class | Val Instances | Precision | Recall | **mAP@0.50** | mAP@50:95 |
|---|---:|---:|---:|---:|---:|
| `longitudinal_crack` (`D00`) | 245 | 0.6636 | 0.6694 | **0.7133** | 0.3794 |
| `transverse_crack` (`D10`) | 232 | 0.6756 | 0.7586 | **0.7767** | 0.4373 |
| `pothole` (`D40`) | 21 | 0.8187 | 0.6190 | **0.7201** | 0.4110 |
| **ALL (Macro)** | **498** | **0.7193** | **0.6824** | **0.7367** | **0.4092** |

![Training Convergence and Per-Class mAP@0.50](results/figures/fig5_detector_results.png)

---

## 2. Pose-Based Geolocation & Duplicate Merging Verification

Verified via `src/verify_geoloc.py` on **279 real synchronized pose frames** extracted from outdoor AUTO waypoint flight `008-20261102-033039.bin` (OV3660 intrinsics `fx=fy=1016.1 px`, nadir mount) with 18 synthetic road targets under realistic sensor noise:
- **Camera GNSS Baseline (Frame):** Median `1.687 m` · P95 `2.952 m`
- **Pose-Based Ray-Plane Projection (Frame):** Median **`0.644 m`** (**−61.8%**) · P95 `1.306 m`
- **After Fixed-Radius Merging (`R = 1.5 m`, Map-Level):** Median **`0.279 m`** (target `≤ 2.0 m`) · P95 `0.755 m` · Recall **`94.4%`** (all GT) / **`100.0%`** (FOV-visible)

---

## 3. Repository Structure

```text
Nexus2026/
├── notebooks/
│   └── train_rdd2022_baseline.ipynb        # Colab L4 1-click RDD2022 training notebook (Figshare Range stream)
├── src/
│   ├── geoloc_pipeline.py                  # DataFlash .bin parser, ray-plane projection, merging, GeoJSON/CSV export
│   ├── verify_geoloc.py                    # Geometric verification on real Flight 008 telemetry
│   ├── make_detector_figures.py            # Convergence & per-class ablation figure generator
│   └── gis_review_demo.html                # Standalone interactive Leaflet GIS review & export prototype
├── weights/
│   ├── stage1_yolo11s_640_best.pt          # Stage 1 multi-country YOLO11s weights (19.2 MB)
│   └── stage2b_yolo11m_960_best.pt         # Stage 2B UAV-domain YOLO11m weights (40.6 MB, 0.7367 mAP@0.50 +TTA)
└── results/
    ├── stage1_yolo11s_640/                 # Stage 1 metrics_summary.json, results.csv, val predictions
    ├── stage2_yolo11m_960_20ep/            # Stage 2 ablation_summary.json, results.csv, val predictions
    ├── stage2b_yolo11m_960_45ep/           # Stage 2B stage2b_summary.json, results.csv, val predictions
    ├── geoloc_verification/                # verification_metrics.json, GeoJSON, CSV worklist, flight track
    └── figures/                            # Publication-ready figures (fig1–fig6)
```

### Export ONNX from Best Weights
```bash
yolo export model=weights/stage2b_yolo11m_960_best.pt format=onnx imgsz=960 opset=17 simplify=True
```
