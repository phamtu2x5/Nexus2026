"""Pose-based road-damage geolocation, duplicate merging, and GIS export prototype.

NEXUS 2026 — Team UIA (NEXUS2026-B019)
Project: AI-Assisted Road Damage Detection and Mapping with Autonomous UAVs

Implements:
1. Pure-Python ArduPilot DataFlash (.bin) pose extractor (POS + ATT messages).
2. Calibrated pinhole camera undistortion & nadir ray-plane projection onto a
   locally planar road surface using UAV GNSS position, AGL height, and attitude
   (roll, pitch, yaw).
3. Fixed-radius per-class duplicate merging across overlapping frames with full
   source-frame traceability and ambiguity flagging.
4. GeoJSON (RFC 7946) and CSV maintenance worklist exporters.
"""

from __future__ import annotations

import csv
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

EARTH_RADIUS_M = 6_378_137.0


@dataclass(frozen=True)
class CameraIntrinsics:
    """Calibrated camera parameters (defaults from XLA camera_profile.yaml OV3660)."""

    width: int = 640
    height: int = 480
    fx: float = 1016.1
    fy: float = 1016.1
    cx: float = 320.0
    cy: float = 240.0
    dist_coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def dist(self) -> np.ndarray:
        return np.array(self.dist_coeffs, dtype=np.float64).reshape(-1, 1)


@dataclass(frozen=True)
class FlightPose:
    """Synchronized UAV pose at frame exposure time."""

    time_s: float
    lat: float
    lon: float
    alt_agl_m: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class FrameDetection:
    """Single 2D bounding-box detection on a UAV image frame."""

    frame_id: str
    class_name: str
    confidence: float
    u_px: float
    v_px: float
    bbox_xyxy: tuple[float, float, float, float]
    pose: FlightPose


@dataclass
class ProjectedDetection:
    """Detection projected onto the road plane in geographic coordinates."""

    det: FrameDetection
    lat: float
    lon: float
    north_m: float
    east_m: float
    camera_lat: float
    camera_lon: float


@dataclass
class MapDefectRecord:
    """Merged map-level defect record traceable to source UAV frames."""

    record_id: str
    class_name: str
    lat: float
    lon: float
    confidence_mean: float
    confidence_max: float
    frame_count: int
    source_frames: list[str]
    spread_m: float
    ambiguous: bool = False
    review_status: str = "pending"
    route_id: str = "flight-008-segA"
    representative_frame: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def extract_flight_poses(bin_path: str | Path, min_alt_m: float = 2.0) -> list[FlightPose]:
    """Extract synchronized (POS, ATT) poses directly from an ArduPilot DataFlash .bin log."""
    data = Path(bin_path).read_bytes()
    n = len(data)

    # Pass 1: parse FMT headers (0xA3 0x95 0x80)
    fmts: dict[int, tuple[str, int, str, list[str]]] = {}
    i = 0
    while i < n - 89:
        if data[i] == 0xA3 and data[i + 1] == 0x95 and data[i + 2] == 0x80:
            msg_type, length, raw_name, raw_fmt, raw_cols = struct.unpack(
                "<BB4s16s64s", data[i + 3 : i + 89]
            )
            name = raw_name.rstrip(b"\x00").decode("ascii", "ignore")
            fmt = raw_fmt.rstrip(b"\x00").decode("ascii", "ignore")
            cols = raw_cols.rstrip(b"\x00").decode("ascii", "ignore").split(",")
            fmts[msg_type] = (name, length, fmt, cols)
            i += 89
        else:
            i += 1

    # ArduPilot DataFlash format character -> Python struct format
    df_to_struct = {
        "a": "32h",
        "b": "b",
        "B": "B",
        "h": "h",
        "H": "H",
        "i": "i",
        "I": "I",
        "f": "f",
        "d": "d",
        "n": "4s",
        "N": "16s",
        "Z": "64s",
        "c": "h",
        "C": "H",
        "e": "i",
        "E": "I",
        "L": "i",
        "M": "B",
        "q": "q",
        "Q": "Q",
    }

    pos_records: list[tuple[float, float, float, float]] = []
    att_records: list[tuple[float, float, float, float]] = []

    compiled: dict[int, tuple[str, int, struct.Struct, dict[str, int]]] = {}
    for mtype, (name, length, fmt, cols) in fmts.items():
        if name in ("POS", "ATT"):
            sfmt = "<" + "".join(df_to_struct[ch] for ch in fmt)
            st = struct.Struct(sfmt)
            if st.size + 3 == length:
                compiled[mtype] = (name, length, st, {c: idx for idx, c in enumerate(cols)})

    # Pass 2: stream POS and ATT messages
    i = 0
    while i < n - 3:
        if data[i] == 0xA3 and data[i + 1] == 0x95:
            mtype = data[i + 2]
            if mtype in fmts:
                length = fmts[mtype][1]
                if length >= 3 and i + length <= n:
                    if mtype in compiled:
                        name, _, st, col_idx = compiled[mtype]
                        vals = st.unpack_from(data, i + 3)
                        t_s = vals[col_idx["TimeUS"]] * 1e-6
                        if name == "POS":
                            lat = vals[col_idx["Lat"]] * 1e-7
                            lon = vals[col_idx["Lng"]] * 1e-7
                            rel_alt = float(vals[col_idx["RelHomeAlt"]])
                            if abs(lat) > 1.0 and abs(lon) > 1.0:
                                pos_records.append((t_s, lat, lon, rel_alt))
                        elif name == "ATT":
                            roll = float(vals[col_idx["Roll"]])
                            pitch = float(vals[col_idx["Pitch"]])
                            yaw = float(vals[col_idx["Yaw"]])
                            att_records.append((t_s, roll, pitch, yaw))
                    i += length
                    continue
        i += 1

    if not pos_records or not att_records:
        return []

    att_times = np.array([a[0] for a in att_records], dtype=np.float64)
    poses: list[FlightPose] = []
    t0 = pos_records[0][0]
    for t_s, lat, lon, alt in pos_records:
        if alt < min_alt_m:
            continue
        idx = int(np.searchsorted(att_times, t_s))
        idx = min(max(idx, 0), len(att_records) - 1)
        _, roll, pitch, yaw = att_records[idx]
        poses.append(
            FlightPose(
                time_s=t_s - t0,
                lat=lat,
                lon=lon,
                alt_agl_m=alt,
                roll_deg=roll,
                pitch_deg=pitch,
                yaw_deg=yaw,
            )
        )
    return poses


def euler_body_to_ned(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Rotation matrix R_nb from FRD body frame to NED world frame (Z-Y-X / 3-2-1)."""
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)

    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def latlon_to_ne_m(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """Local tangent plane (North, East) offset in meters relative to (ref_lat, ref_lon)."""
    dlat = math.radians(lat - ref_lat)
    dlon = math.radians(lon - ref_lon)
    north = dlat * EARTH_RADIUS_M
    east = dlon * EARTH_RADIUS_M * math.cos(math.radians(ref_lat))
    return north, east


def ne_m_to_latlon(north_m: float, east_m: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """Convert local (North, East) offset in meters back to (lat, lon)."""
    lat = ref_lat + math.degrees(north_m / EARTH_RADIUS_M)
    lon = ref_lon + math.degrees(east_m / (EARTH_RADIUS_M * math.cos(math.radians(ref_lat))))
    return lat, lon


# Nadir camera frame -> UAV body FRD frame:
# Camera optical axis (+z_c) points down (+Z_body)
# Camera image right (+x_c) points starboard (+Y_body)
# Camera image down (+y_c) points aft (-X_body)
R_CAM_TO_BODY_NADIR = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def project_pixel_to_road(
    u_px: float,
    v_px: float,
    pose: FlightPose,
    cam: CameraIntrinsics,
) -> tuple[float, float, float, float] | None:
    """Undistort image pixel (u, v) and project onto horizontal road plane at pose.alt_agl_m.

    Returns (lat, lon, dN_m, dE_m) or None if the ray does not intersect below the UAV.
    """
    pts = np.array([[[u_px, v_px]]], dtype=np.float64)
    undist = cv2.undistortPoints(pts, cam.K, cam.dist)
    xc, yc = float(undist[0, 0, 0]), float(undist[0, 0, 1])

    ray_cam = np.array([xc, yc, 1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)

    ray_body = R_CAM_TO_BODY_NADIR @ ray_cam
    r_nb = euler_body_to_ned(pose.roll_deg, pose.pitch_deg, pose.yaw_deg)
    ray_ned = r_nb @ ray_body

    # Road plane is at z_ned = +alt_agl_m (Down is positive in NED)
    if ray_ned[2] <= 0.15 or pose.alt_agl_m <= 0.2:
        return None

    scale = pose.alt_agl_m / ray_ned[2]
    d_north = float(ray_ned[0] * scale)
    d_east = float(ray_ned[1] * scale)
    lat, lon = ne_m_to_latlon(d_north, d_east, pose.lat, pose.lon)
    return lat, lon, d_north, d_east


def project_road_to_pixel(
    target_lat: float,
    target_lon: float,
    pose: FlightPose,
    cam: CameraIntrinsics,
) -> tuple[float, float] | None:
    """Inverse projection: project a road-surface GPS coordinate into image pixel (u, v)."""
    dn, de = latlon_to_ne_m(target_lat, target_lon, pose.lat, pose.lon)
    vec_ned = np.array([dn, de, pose.alt_agl_m], dtype=np.float64)
    r_nb = euler_body_to_ned(pose.roll_deg, pose.pitch_deg, pose.yaw_deg)
    vec_body = r_nb.T @ vec_ned
    vec_cam = R_CAM_TO_BODY_NADIR.T @ vec_body
    if vec_cam[2] <= 0.2:
        return None
    u = cam.fx * (vec_cam[0] / vec_cam[2]) + cam.cx
    v = cam.fy * (vec_cam[1] / vec_cam[2]) + cam.cy
    if 0.0 <= u < cam.width and 0.0 <= v < cam.height:
        return float(u), float(v)
    return None


def merge_duplicate_detections(
    projected: list[ProjectedDetection],
    merge_radius_m: float = 1.5,
    route_id: str = "flight-008-segA",
) -> list[MapDefectRecord]:
    """Group compatible per-class detections across overlapping frames within a fixed radius.

    Follows supervisor feedback: merge_radius_m is fixed prior to evaluation.
    """
    if not projected:
        return []

    ref_lat = projected[0].lat
    ref_lon = projected[0].lon
    coords = [latlon_to_ne_m(p.lat, p.lon, ref_lat, ref_lon) for p in projected]

    # Sort descending by confidence so highest-confidence detections seed clusters deterministically
    order = sorted(range(len(projected)), key=lambda idx: projected[idx].det.confidence, reverse=True)
    clusters: list[list[int]] = []

    for idx in order:
        p = projected[idx]
        n_i, e_i = coords[idx]
        best_c = -1
        best_d = merge_radius_m
        for c_idx, members in enumerate(clusters):
            if projected[members[0]].det.class_name != p.det.class_name:
                continue
            cn = sum(coords[m][0] for m in members) / len(members)
            ce = sum(coords[m][1] for m in members) / len(members)
            dist = math.hypot(n_i - cn, e_i - ce)
            if dist <= best_d:
                best_d = dist
                best_c = c_idx
        if best_c >= 0:
            clusters[best_c].append(idx)
        else:
            clusters.append([idx])

    records: list[MapDefectRecord] = []
    for k, members in enumerate(clusters, start=1):
        items = [projected[m] for m in members]
        weights = np.array([it.det.confidence for it in items], dtype=np.float64)
        w_sum = float(np.sum(weights))
        mean_n = float(sum(coords[m][0] * projected[m].det.confidence for m in members) / w_sum)
        mean_e = float(sum(coords[m][1] * projected[m].det.confidence for m in members) / w_sum)
        lat, lon = ne_m_to_latlon(mean_n, mean_e, ref_lat, ref_lon)

        spread = max(
            math.hypot(coords[m][0] - mean_n, coords[m][1] - mean_e) for m in members
        )
        best_item = max(items, key=lambda it: it.det.confidence)
        # Flag ambiguous if single-frame low confidence or wide spatial spread
        ambiguous = (len(items) == 1 and best_item.det.confidence < 0.65) or (spread > 0.85 * merge_radius_m)

        records.append(
            MapDefectRecord(
                record_id=f"DEF-{k:03d}",
                class_name=items[0].det.class_name,
                lat=lat,
                lon=lon,
                confidence_mean=float(np.mean(weights)),
                confidence_max=float(np.max(weights)),
                frame_count=len(items),
                source_frames=sorted({it.det.frame_id for it in items}),
                spread_m=round(spread, 3),
                ambiguous=ambiguous,
                review_status="flagged" if ambiguous else "pending",
                route_id=route_id,
                representative_frame=best_item.det.frame_id,
            )
        )
    return records


def export_geojson(records: list[MapDefectRecord], out_path: str | Path) -> Path:
    """Export map-level defect records to RFC 7946 GeoJSON ([lon, lat])."""
    fc = {
        "type": "FeatureCollection",
        "metadata": {
            "project": "NEXUS 2026 — Team UIA (NEXUS2026-B019)",
            "record_count": len(records),
        },
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(r.lon, 7), round(r.lat, 7)]},
                "properties": {
                    "record_id": r.record_id,
                    "class_name": r.class_name,
                    "confidence_mean": round(r.confidence_mean, 4),
                    "confidence_max": round(r.confidence_max, 4),
                    "frame_count": r.frame_count,
                    "source_frames": r.source_frames,
                    "representative_frame": r.representative_frame,
                    "spread_m": r.spread_m,
                    "ambiguous": r.ambiguous,
                    "review_status": r.review_status,
                    "route_id": r.route_id,
                },
            }
            for r in records
        ],
    }
    p = Path(out_path)
    p.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return p


def export_csv(records: list[MapDefectRecord], out_path: str | Path) -> Path:
    """Export supervisor-ready maintenance worklist CSV."""
    p = Path(out_path)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "record_id",
                "route_id",
                "class_name",
                "latitude",
                "longitude",
                "confidence_mean",
                "confidence_max",
                "frame_count",
                "representative_frame",
                "spread_m",
                "ambiguous",
                "review_status",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.record_id,
                    r.route_id,
                    r.class_name,
                    f"{r.lat:.7f}",
                    f"{r.lon:.7f}",
                    f"{r.confidence_mean:.4f}",
                    f"{r.confidence_max:.4f}",
                    r.frame_count,
                    r.representative_frame,
                    f"{r.spread_m:.3f}",
                    r.ambiguous,
                    r.review_status,
                ]
            )
    return p
