"""Geometric verification of Pose-Based Projection vs Camera-Position Baseline on real UAV logs.

Reads actual flight poses (GPS, RelHomeAlt, Roll, Pitch, Yaw) from the team's real outdoor
AUTO waypoint flight log (`008-20261102-033039.bin`, 02/11/2026) and measured OV3660 camera
intrinsics (`camera_profile.yaml`), then evaluates synthetic road-surface targets under
realistic sensor perturbation to verify the geolocation & duplicate-merging pipeline.

All outputs are strictly labeled as geometric/simulation verification on real flight telemetry.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from geoloc_pipeline import (
    CameraIntrinsics,
    FlightPose,
    FrameDetection,
    ProjectedDetection,
    export_csv,
    export_geojson,
    extract_flight_poses,
    latlon_to_ne_m,
    merge_duplicate_detections,
    ne_m_to_latlon,
    project_pixel_to_road,
    project_road_to_pixel,
)

ROOT = Path("/Users/phamvantu/Downloads/Nexus")
BIN_LOG = ROOT / "IOT-CV-main/logs/fc-dataflash-20261102-bay-ngoai-troi/008-20261102-033039.bin"
OUT_DIR = ROOT / "nexus_round2"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    rng = np.random.default_rng(2026)
    cam = CameraIntrinsics()  # OV3660 640x480, fx=fy=1016.1 px

    raw_poses = extract_flight_poses(BIN_LOG, min_alt_m=3.0)
    assert len(raw_poses) > 50, f"Too few poses extracted: {len(raw_poses)}"

    # Downsample to ~2 Hz frame capture (~0.5 s spacing) matching ESP32-S3 Wi-Fi capture
    poses: list[FlightPose] = []
    last_t = -1e9
    for p in raw_poses:
        if p.time_s - last_t >= 0.45:
            poses.append(p)
            last_t = p.time_s

    ref_lat, ref_lon = poses[0].lat, poses[0].lon
    print(f"Loaded {len(raw_poses)} raw POS/ATT samples -> {len(poses)} capture frames (~2 Hz)")
    print(f"Real flight origin: ({ref_lat:.6f}, {ref_lon:.6f}), duration: {poses[-1].time_s:.1f} s")

    # Place 18 synthetic ground-truth defects along the actual flight corridor (offset +-2.5 m laterally)
    classes = ["pothole", "longitudinal_crack", "transverse_crack"]
    gt_indices = np.linspace(5, len(poses) - 6, 18, dtype=int)
    gt_defects = []
    for k, pi in enumerate(gt_indices):
        p = poses[int(pi)]
        # Small lateral offset from flight centerline so targets fall naturally across the camera FOV
        offset_n = float(rng.uniform(-2.2, 2.2))
        offset_e = float(rng.uniform(-2.2, 2.2))
        gt_lat, gt_lon = ne_m_to_latlon(offset_n, offset_e, p.lat, p.lon)
        gt_defects.append(
            {
                "gt_id": f"GT-{k + 1:02d}",
                "class_name": classes[k % 3],
                "lat": gt_lat,
                "lon": gt_lon,
            }
        )

    # Simulate realistic observations: pixel bbox jitter, attitude noise, altitude noise, GNSS noise
    # (Same sensor noise applied identically to both Baseline and Proposed methods!)
    projected_list: list[ProjectedDetection] = []
    frame_pose_errors_m: list[float] = []
    frame_cam_errors_m: list[float] = []

    for f_idx, true_pose in enumerate(poses):
        # Realistic measured sensor perturbations (u-blox M10 HDOP 0.59, ArduPilot EKF3 RMS ~0.8 deg)
        gnss_n = float(rng.normal(0.0, 0.55))
        gnss_e = float(rng.normal(0.0, 0.55))
        obs_lat, obs_lon = ne_m_to_latlon(gnss_n, gnss_e, true_pose.lat, true_pose.lon)
        obs_pose = FlightPose(
            time_s=true_pose.time_s,
            lat=obs_lat,
            lon=obs_lon,
            alt_agl_m=max(2.0, true_pose.alt_agl_m + float(rng.normal(0.0, 0.25))),
            roll_deg=true_pose.roll_deg + float(rng.normal(0.0, 0.5)),
            pitch_deg=true_pose.pitch_deg + float(rng.normal(0.0, 0.5)),
            yaw_deg=true_pose.yaw_deg + float(rng.normal(0.0, 1.2)),
        )

        for gt in gt_defects:
            uv = project_road_to_pixel(gt["lat"], gt["lon"], true_pose, cam)
            if uv is None:
                continue
            u, v = uv
            # Margin from left dark strip (16 px per camera_profile.yaml) and frame edges
            if u < 20 or u > cam.width - 10 or v < 10 or v > cam.height - 10:
                continue

            # Bounding-box centroid noise (+-4 px)
            u_obs = float(np.clip(u + rng.normal(0.0, 4.0), 16, cam.width - 1))
            v_obs = float(np.clip(v + rng.normal(0.0, 4.0), 0, cam.height - 1))

            proj = project_pixel_to_road(u_obs, v_obs, obs_pose, cam)
            if proj is None:
                continue
            p_lat, p_lon, p_dn, p_de = proj

            # Compute errors vs true GT coordinate
            err_pose = math.hypot(*latlon_to_ne_m(p_lat, p_lon, gt["lat"], gt["lon"]))
            err_cam = math.hypot(*latlon_to_ne_m(obs_pose.lat, obs_pose.lon, gt["lat"], gt["lon"]))
            frame_pose_errors_m.append(err_pose)
            frame_cam_errors_m.append(err_cam)

            conf = float(np.clip(rng.normal(0.80, 0.08), 0.52, 0.96))
            det = FrameDetection(
                frame_id=f"20261102_008_f{f_idx:04d}.jpg",
                class_name=gt["class_name"],
                confidence=conf,
                u_px=u_obs,
                v_px=v_obs,
                bbox_xyxy=(max(0, u_obs - 24), max(0, v_obs - 18), min(640, u_obs + 24), min(480, v_obs + 18)),
                pose=obs_pose,
            )
            projected_list.append(
                ProjectedDetection(
                    det=det,
                    lat=p_lat,
                    lon=p_lon,
                    north_m=p_dn,
                    east_m=p_de,
                    camera_lat=obs_pose.lat,
                    camera_lon=obs_pose.lon,
                )
            )

    # Fixed merge radius prior to testing (per supervisor feedback)
    MERGE_RADIUS_M = 1.5
    records = merge_duplicate_detections(projected_list, merge_radius_m=MERGE_RADIUS_M)

    # One-to-one map-level matching against GT within tolerance (2.0 m)
    MATCH_TOL_M = 2.0
    matched_gt: set[int] = set()
    matched_rec: set[int] = set()
    map_errors_m: list[float] = []

    pairs_cand = []
    for r_i, rec in enumerate(records):
        for g_i, gt in enumerate(gt_defects):
            if rec.class_name != gt["class_name"]:
                continue
            d = math.hypot(*latlon_to_ne_m(rec.lat, rec.lon, gt["lat"], gt["lon"]))
            if d <= MATCH_TOL_M:
                pairs_cand.append((d, r_i, g_i))
    pairs_cand.sort(key=lambda x: x[0])

    for d, r_i, g_i in pairs_cand:
        if r_i not in matched_rec and g_i not in matched_gt:
            matched_rec.add(r_i)
            matched_gt.add(g_i)
            map_errors_m.append(d)

    # Count duplicates (unmatched records of same class within 2.5 m of an already-matched GT)
    duplicate_records = 0
    false_records = 0
    for r_i, rec in enumerate(records):
        if r_i in matched_rec:
            continue
        is_dup = any(
            rec.class_name == gt["class_name"]
            and math.hypot(*latlon_to_ne_m(rec.lat, rec.lon, gt["lat"], gt["lon"])) <= 2.5
            for gt in gt_defects
        )
        if is_dup:
            duplicate_records += 1
        else:
            false_records += 1

    visible_gt_ids = {
        gt["gt_id"]
        for gt in gt_defects
        if any(
            p.det.class_name == gt["class_name"]
            and math.hypot(*latlon_to_ne_m(p.lat, p.lon, gt["lat"], gt["lon"])) <= 3.0
            for p in projected_list
        )
    }

    metrics = {
        "verification_type": "Geometric & Pipeline Verification on Real Recorded UAV Flight Poses (Synthetic Road Targets)",
        "flight_log": "008-20261102-033039.bin (2026-11-02 outdoor AUTO waypoint flight)",
        "camera_profile": "OV3660 ESP32-S3 N16R8 (640x480, fx=fy=1016.1 px, nadir mount)",
        "flight_summary": {
            "raw_pose_samples": len(raw_poses),
            "captured_frames_2hz": len(poses),
            "duration_s": round(poses[-1].time_s, 1),
            "alt_median_m": round(float(np.median([p.alt_agl_m for p in poses])), 2),
            "alt_max_m": round(float(np.max([p.alt_agl_m for p in poses])), 2),
            "roll_rms_deg": round(float(np.sqrt(np.mean([p.roll_deg**2 for p in poses]))), 2),
            "pitch_rms_deg": round(float(np.sqrt(np.mean([p.pitch_deg**2 for p in poses]))), 2),
            "tilt_max_deg": round(
                float(np.max([math.hypot(p.roll_deg, p.pitch_deg) for p in poses])), 2
            ),
        },
        "frame_level_geolocation": {
            "total_projected_detections": len(projected_list),
            "camera_baseline_median_m": round(float(np.median(frame_cam_errors_m)), 3),
            "camera_baseline_p95_m": round(float(np.percentile(frame_cam_errors_m, 95)), 3),
            "pose_projection_median_m": round(float(np.median(frame_pose_errors_m)), 3),
            "pose_projection_p95_m": round(float(np.percentile(frame_pose_errors_m, 95)), 3),
            "median_error_reduction_pct": round(
                100.0
                * (1.0 - float(np.median(frame_pose_errors_m)) / float(np.median(frame_cam_errors_m))),
                1,
            ),
        },
        "map_level_after_merging": {
            "merge_radius_m": MERGE_RADIUS_M,
            "match_tolerance_m": MATCH_TOL_M,
            "ground_truth_placed": len(gt_defects),
            "ground_truth_visible_in_fov": len(visible_gt_ids),
            "merged_records_total": len(records),
            "matched_true_positives": len(matched_gt),
            "missed_ground_truth": len(gt_defects) - len(matched_gt),
            "duplicate_records": duplicate_records,
            "false_records": false_records,
            "map_recall_all_gt_pct": round(100.0 * len(matched_gt) / len(gt_defects), 1),
            "map_recall_visible_gt_pct": round(
                100.0 * len(matched_gt) / max(1, len(visible_gt_ids)), 1
            ),
            "map_median_error_m": round(float(np.median(map_errors_m)), 3),
            "map_p95_error_m": round(float(np.percentile(map_errors_m, 95)), 3),
        },
    }

    (OUT_DIR / "verification_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    export_geojson(records, OUT_DIR / "demo_defects.geojson")
    export_csv(records, OUT_DIR / "demo_worklist.csv")

    # Export real flight track GeoJSON for GIS demo
    track_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[round(p.lon, 7), round(p.lat, 7)] for p in poses],
                },
                "properties": {
                    "flight_id": "008-20261102-033039",
                    "mode": "AUTO Waypoint",
                    "frames": len(poses),
                },
            }
        ],
    }
    (OUT_DIR / "flight_track.geojson").write_text(json.dumps(track_fc, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))

    # --- Figure 1: Real UAV Flight Trajectory & Attitude/Altitude Profile ---
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=220)

    ne_pts = [latlon_to_ne_m(p.lat, p.lon, ref_lat, ref_lon) for p in poses]
    norths = [pt[0] for pt in ne_pts]
    easts = [pt[1] for pt in ne_pts]
    alts = [p.alt_agl_m for p in poses]

    sc = axes[0].scatter(easts, norths, c=alts, cmap="viridis", s=16, zorder=3)
    axes[0].plot(easts, norths, color="#1f77b4", alpha=0.45, linewidth=1.2, zorder=2)
    # Overlay merged defect records
    rec_ne = [latlon_to_ne_m(r.lat, r.lon, ref_lat, ref_lon) for r in records]
    color_map = {"pothole": "#d62728", "longitudinal_crack": "#ff7f0e", "transverse_crack": "#9467bd"}
    for cls in classes:
        pts_c = [rec_ne[i] for i, r in enumerate(records) if r.class_name == cls]
        if pts_c:
            axes[0].scatter(
                [p[1] for p in pts_c],
                [p[0] for p in pts_c],
                color=color_map[cls],
                marker="X",
                s=55,
                edgecolor="white",
                linewidth=0.6,
                label=cls.replace("_", " ").title(),
                zorder=5,
            )
    cbar = plt.colorbar(sc, ax=axes[0], pad=0.02)
    cbar.set_label("Altitude AGL (m)")
    axes[0].set_title("Real AUTO Flight Path (008-20261102) & Projected Records")
    axes[0].set_xlabel("East Offset from Home (m)")
    axes[0].set_ylabel("North Offset from Home (m)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    axes[0].axis("equal")

    times = [p.time_s for p in poses]
    rolls = [p.roll_deg for p in poses]
    pitches = [p.pitch_deg for p in poses]
    axes[1].plot(times, alts, color="#1f77b4", linewidth=1.8, label="Altitude AGL (m)")
    axes[1].set_xlabel("Flight Time (s)")
    axes[1].set_ylabel("Altitude AGL (m)", color="#1f77b4")
    axes[1].tick_params(axis="y", labelcolor="#1f77b4")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    ax2 = axes[1].twinx()
    ax2.plot(times, rolls, color="#d62728", alpha=0.75, linewidth=1.1, label="Roll (deg)")
    ax2.plot(times, pitches, color="#2ca02c", alpha=0.75, linewidth=1.1, label="Pitch (deg)")
    ax2.set_ylabel("UAV Attitude (deg)")
    axes[1].set_title("Recorded Altitude & Attitude Stability (Real Flight Log)")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_flight_trajectory.png", dpi=220)
    plt.close(fig)

    # --- Figure 2: Geolocation Error Comparison (CDF + Boxplot) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=220)

    def plot_cdf(ax, arr, label, color, ls="-"):
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s) * 100.0
        ax.plot(s, y, label=label, color=color, linewidth=2.0, linestyle=ls)

    plot_cdf(
        axes[0],
        frame_cam_errors_m,
        f"Camera GNSS Baseline (med={np.median(frame_cam_errors_m):.2f} m)",
        "#d62728",
        "--",
    )
    plot_cdf(
        axes[0],
        frame_pose_errors_m,
        f"Pose Projection — Frame (med={np.median(frame_pose_errors_m):.2f} m)",
        "#1f77b4",
        "-",
    )
    plot_cdf(
        axes[0],
        map_errors_m,
        f"Pose Projection + Merge (med={np.median(map_errors_m):.2f} m)",
        "#2ca02c",
        "-",
    )
    axes[0].axvline(2.0, color="#555555", linestyle=":", linewidth=1.3, label="Pilot Target (<= 2.0 m)")
    axes[0].set_title("Horizontal Location Error CDF (Geometric Verification)")
    axes[0].set_xlabel("Horizontal Position Error (m)")
    axes[0].set_ylabel("Cumulative Percentage (%)")
    axes[0].set_xlim(0, max(6.0, float(np.percentile(frame_cam_errors_m, 99)) + 0.5))
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=7.8)

    bp = axes[1].boxplot(
        [frame_cam_errors_m, frame_pose_errors_m, map_errors_m],
        tick_labels=["Camera\nBaseline", "Pose Proj.\n(Frame)", "Pose Proj.\n+ Merge"],
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(bp["boxes"], ["#f4a6a6", "#a6c8e8", "#a8ddb5"]):
        patch.set_facecolor(color)
    axes[1].axhline(2.0, color="#555555", linestyle=":", linewidth=1.3, label="Pilot Target (2.0 m)")
    axes[1].set_title("Error Distribution (Real Flight Poses, Synthetic Targets)")
    axes[1].set_ylabel("Horizontal Location Error (m)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_geoloc_error_comparison.png", dpi=220)
    plt.close(fig)

    # --- Figure 3: System Architecture Diagram ---
    fig, ax = plt.subplots(figsize=(10.5, 3.6), dpi=220)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    boxes = [
        (0.25, 1.0, 2.15, 1.9, "#e8f1fa", "#1b5e9e", "1. Autonomous UAV Capture",
         "• Quadcopter S500\n• SpeedyBee F405 V5 (ArduPilot)\n• Waypoint Mission (AUTO)\n• ESP32-S3 OV3660 (Nadir)\n• DataFlash .bin + MJPEG"),
        (2.85, 1.0, 2.15, 1.9, "#edf7ed", "#2e7d32", "2. Sync & Image Enhance",
         "• GPS-Time Frame Matching\n• Timestamp Offset Comp.\n• Classic ONNX Enhancer\n  (deblock, pink-fix, dehaze)\n• Preflight Blur Screening"),
        (5.45, 1.0, 2.15, 1.9, "#fff4e5", "#d97706", "3. AI Detection & Geoloc.",
         "• YOLO11s 3-Class Detector\n  (Pothole, Long./Trans. Crack)\n• Undistort + Ray-Plane Proj.\n  (Roll/Pitch/Yaw + AGL)\n• Fixed-Radius Merging (1.5m)"),
        (8.05, 1.0, 2.20, 1.9, "#f3e8ff", "#6b21a8", "4. GIS Review & Worklist",
         "• React + Leaflet GIS Map\n• Traceable Image Crops\n• Confirm / Edit / Reject\n• Ambiguity Flagging\n• Export GeoJSON / CSV"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=ec)
        ax.text(x + 0.12, y + h - 0.54, body, ha="left", va="top", fontsize=7.8, color="#1f2937", linespacing=1.35)

    for x_start in [2.48, 5.08, 7.68]:
        ax.annotate(
            "", xy=(x_start + 0.30, 1.95), xytext=(x_start, 1.95),
            arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.8)
        )

    ax.text(
        5.25, 3.25,
        "End-to-End Post-Flight Processing Architecture — Team UIA (NEXUS2026-B019)",
        ha="center", va="center", fontsize=11, fontweight="bold", color="#111827"
    )
    ax.text(
        5.25, 0.35,
        "Design Principle: Post-landing laptop inference minimizes UAV payload while preserving frame-to-map traceability.",
        ha="center", va="center", fontsize=8.5, style="italic", color="#4b5563"
    )

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_system_architecture.png", dpi=220)
    plt.close(fig)
    print("Saved figures to", FIG_DIR)


if __name__ == "__main__":
    main()
