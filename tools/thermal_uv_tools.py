#!/usr/bin/env python3
"""
Thermal-to-UV workflow helpers.

Public workflow:
1) batch-csv2image          Parse thermal CSV files into temperature maps.
2) extract-basecolor        Extract the mesh UV texture for alignment.
3) scan-dataset             Scan and group dataset objects/front-back views.
4) serve-web-ui             Open the browser canvas UI for alignment and review.
5) finalize-glb             Compose the final UV heatmap and export a white+thermal GLB.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import io
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Iterable

import cv2
import numpy as np
from pygltflib import (
    GLTF2,
    BufferView,
    Image as GLTFImage,
    Material,
    PbrMetallicRoughness,
    Texture,
    TextureInfo,
)
from scipy import ndimage


def ensure_parent(path: Path) -> None:
    """确保目标路径的父目录存在。"""
    path.parent.mkdir(parents=True, exist_ok=True)


def read_csv_rows_robust(csv_path: Path) -> tuple[list[list[str]], str, str]:
    """以多编码容错方式读取热成像 CSV，并返回行内容与解码信息。"""
    raw = csv_path.read_bytes()
    # Some IR CSV files contain non-UTF8 metadata (e.g. original path strings).
    # Fallback to tolerant decoding so thermal matrix parsing can continue.
    attempts = [
        ("utf-8-sig", "strict"),
        ("gb18030", "strict"),
        ("utf-8-sig", "ignore"),
        ("gb18030", "ignore"),
        ("latin-1", "strict"),
    ]
    last_err: Exception | None = None
    for encoding, errors in attempts:
        try:
            text = raw.decode(encoding=encoding, errors=errors)
            rows = list(csv.reader(io.StringIO(text)))
            return rows, encoding, errors
        except Exception as e:  # pragma: no cover
            last_err = e
            continue
    raise ValueError(f"Failed to decode CSV: {csv_path} ({last_err})")


def load_thermal_csv(csv_path: Path) -> np.ndarray:
    """从热成像 CSV 解析二维温度矩阵。"""
    rows, used_encoding, used_errors = read_csv_rows_robust(csv_path)
    if used_encoding != "utf-8-sig" or used_errors != "strict":
        print(
            f"Warning: decode fallback used for {csv_path.name} "
            f"(encoding={used_encoding}, errors={used_errors})"
        )

    data_start = None
    expected_cols = None
    for i, row in enumerate(rows):
        if row and row[0].strip() == "Axis Y\\X":
            data_start = i + 1
            numeric_header = 0
            for token in row[1:]:
                token = token.strip()
                if not token:
                    continue
                try:
                    int(float(token))
                except ValueError:
                    continue
                numeric_header += 1
            expected_cols = numeric_header if numeric_header > 0 else None
            break

    if data_start is None:
        raise ValueError(f"Cannot find 'Axis Y\\\\X' table header in {csv_path}")

    values: list[list[float]] = []
    for row in rows[data_start:]:
        if not row:
            continue
        head = row[0].strip()
        if not head:
            continue
        try:
            int(head)
        except ValueError:
            continue

        row_values = []
        for token in row[1:]:
            token = token.strip()
            if not token:
                continue
            try:
                row_values.append(float(token))
            except ValueError:
                break

        if not row_values:
            continue

        if expected_cols is not None:
            if len(row_values) < expected_cols:
                raise ValueError(
                    f"Row {head} has {len(row_values)} values, expected {expected_cols}"
                )
            row_values = row_values[:expected_cols]

        values.append(row_values)

    if not values:
        raise ValueError(f"No thermal matrix values found in {csv_path}")

    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Unexpected matrix shape {arr.shape}")
    return arr


def normalize_temperature(
    arr: np.ndarray, tmin: float | None = None, tmax: float | None = None
) -> tuple[np.ndarray, float, float]:
    """把温度矩阵归一化到 0~1，同时返回使用的最小/最大值。"""
    arr = np.asarray(arr, dtype=np.float32)
    if tmin is None:
        tmin = float(np.nanmin(arr))
    if tmax is None:
        tmax = float(np.nanmax(arr))
    if tmax <= tmin:
        tmax = tmin + 1e-6
    norm = np.clip((arr - tmin) / (tmax - tmin), 0.0, 1.0)
    return norm, tmin, tmax


def colormap_turbo(norm_2d: np.ndarray) -> np.ndarray:
    """将归一化灰度图映射为 Turbo 伪彩色 RGB 图。"""
    u8 = np.clip(norm_2d * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def save_rgb_image(path: Path, rgb: np.ndarray) -> None:
    """保存 RGB 图像到磁盘。"""
    ensure_parent(path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Failed to write image: {path}")


def save_gray_image(path: Path, gray: np.ndarray) -> None:
    """保存灰度图像到磁盘。"""
    ensure_parent(path)
    if not cv2.imwrite(str(path), gray):
        raise RuntimeError(f"Failed to write image: {path}")


def save_rgba_image(path: Path, rgba: np.ndarray) -> None:
    """保存 RGBA 图像到磁盘。"""
    ensure_parent(path)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    if not cv2.imwrite(str(path), bgra):
        raise RuntimeError(f"Failed to write image: {path}")


def resolve_gltf_image_bytes(
    gltf: GLTF2, glb_path: Path, image_index: int
) -> tuple[bytes, str]:
    """解析 GLTF 图像数据，支持 bufferView / data URI / 外部文件。"""
    image = gltf.images[image_index]
    mime = image.mimeType or "application/octet-stream"

    if image.bufferView is not None:
        blob = gltf.binary_blob()
        bv = gltf.bufferViews[image.bufferView]
        start = bv.byteOffset or 0
        end = start + bv.byteLength
        return blob[start:end], mime

    if image.uri is None:
        raise ValueError(f"Image {image_index} has neither uri nor bufferView")

    uri = image.uri
    if uri.startswith("data:"):
        header, b64data = uri.split(",", 1)
        if ";base64" not in header:
            raise ValueError("Only base64 data URIs are supported")
        mime = header.split(";")[0].split(":", 1)[1]
        return base64.b64decode(b64data), mime

    img_path = (glb_path.parent / uri).resolve()
    return img_path.read_bytes(), mime


def extract_basecolor(glb_path: Path, out_image: Path, material_index: int = 0) -> dict:
    """从 GLB 指定材质中提取 baseColor 贴图并写出到文件。"""
    gltf = GLTF2().load_binary(str(glb_path))
    if not gltf.materials:
        raise ValueError("GLB has no materials")
    if material_index < 0 or material_index >= len(gltf.materials):
        raise ValueError(f"material_index out of range: {material_index}")

    mat = gltf.materials[material_index]
    if not mat.pbrMetallicRoughness or not mat.pbrMetallicRoughness.baseColorTexture:
        raise ValueError(f"Material {material_index} has no baseColorTexture")

    tex_index = mat.pbrMetallicRoughness.baseColorTexture.index
    img_index = gltf.textures[tex_index].source
    if img_index is None:
        raise ValueError("Texture has no source image")

    img_bytes, mime = resolve_gltf_image_bytes(gltf, glb_path, img_index)
    ensure_parent(out_image)
    out_image.write_bytes(img_bytes)

    return {
        "material_index": material_index,
        "texture_index": tex_index,
        "image_index": img_index,
        "mime_type": mime,
        "output_image": str(out_image),
    }


def render_uv_wireframe(
    glb_path: Path, out_image: Path, width: int, height: int
) -> None:
    """将 GLB 的 UV 三角边线渲染成一张参考图。"""
    import trimesh

    scene = trimesh.load(str(glb_path), force="scene")
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = (20, 20, 20)

    for geom in scene.geometry.values():
        uv = getattr(getattr(geom, "visual", None), "uv", None)
        faces = getattr(geom, "faces", None)
        if uv is None or faces is None:
            continue
        uv = np.asarray(uv, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        pts = np.column_stack((uv[:, 0] * (width - 1), (1.0 - uv[:, 1]) * (height - 1)))
        for tri in faces:
            poly = np.round(pts[tri]).astype(np.int32)
            cv2.polylines(canvas, [poly], True, (0, 220, 120), 1, cv2.LINE_AA)

    ensure_parent(out_image)
    if not cv2.imwrite(str(out_image), canvas):
        raise RuntimeError(f"Failed to write wireframe: {out_image}")


@dataclass
class StickerTransform:
    """贴纸运动参数。"""

    center_x: float
    center_y: float
    scale: float
    angle_deg: float
    opacity: float

    @classmethod
    def load(cls, path: Path) -> "StickerTransform":
        """从 JSON 加载贴纸变换参数。"""
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            center_x=float(payload.get("center_x", 0.0)),
            center_y=float(payload.get("center_y", 0.0)),
            scale=float(payload.get("scale", 1.0)),
            angle_deg=float(payload.get("angle_deg", 0.0)),
            opacity=float(payload.get("opacity", 0.7)),
        )

    def save(self, path: Path) -> None:
        """将贴纸变换参数保存到 JSON 文件。"""
        ensure_parent(path)
        payload = {
            "center_x": float(self.center_x),
            "center_y": float(self.center_y),
            "scale": float(self.scale),
            "angle_deg": float(self.angle_deg),
            "opacity": float(self.opacity),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def append_binary_chunk(blob: bytearray, data: bytes) -> tuple[bytearray, int, int]:
    """按 4 字节对齐把数据追加到 GLB 二进制块。"""
    pad = (-len(blob)) % 4
    if pad:
        blob.extend(b"\x00" * pad)
    offset = len(blob)
    blob.extend(data)
    return blob, offset, len(data)


def convert_csv_to_image_bundle(
    csv_path: Path,
    out_dir: Path,
    stem: str | None,
    tmin: float | None,
    tmax: float | None,
) -> dict:
    """将单个 CSV 转成温度 NPY、归一化图、伪彩色图及元数据。"""
    arr = load_thermal_csv(csv_path)
    norm, tmin_used, tmax_used = normalize_temperature(arr, tmin, tmax)
    turbo = colormap_turbo(norm)
    gray = np.clip(norm * 255.0, 0, 255).astype(np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_stem = stem or csv_path.stem

    npy_path = out_dir / f"{out_stem}_temperature.npy"
    gray_path = out_dir / f"{out_stem}_temperature_norm.png"
    turbo_path = out_dir / f"{out_stem}_temperature_turbo.png"
    meta_path = out_dir / f"{out_stem}_temperature_meta.json"

    np.save(npy_path, arr.astype(np.float32))
    save_gray_image(gray_path, gray)
    save_rgb_image(turbo_path, turbo)

    meta = {
        "stem": out_stem,
        "csv": str(csv_path),
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "tmin_used": tmin_used,
        "tmax_used": tmax_used,
        "actual_min": float(np.min(arr)),
        "actual_max": float(np.max(arr)),
        "actual_mean": float(np.mean(arr)),
        "temperature_npy": str(npy_path),
        "temperature_norm_png": str(gray_path),
        "temperature_turbo_png": str(turbo_path),
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta["meta_json"] = str(meta_path)
    return meta


def cmd_batch_csv2image(args: argparse.Namespace) -> None:
    """批量处理 CSV 到图像/数组输出。"""
    csv_dir = Path(args.csv_dir)
    out_dir = Path(args.out_dir)
    csv_files = sorted(csv_dir.glob(args.pattern))
    if not csv_files:
        raise ValueError(f"No CSV found: dir={csv_dir} pattern={args.pattern}")

    tmin_global = args.tmin
    tmax_global = args.tmax
    if args.global_normalize and (tmin_global is None or tmax_global is None):
        mins = []
        maxs = []
        for csv_path in csv_files:
            arr = load_thermal_csv(csv_path)
            mins.append(float(np.min(arr)))
            maxs.append(float(np.max(arr)))
        if tmin_global is None:
            tmin_global = min(mins)
        if tmax_global is None:
            tmax_global = max(maxs)
        print(f"Global normalize range: tmin={tmin_global:.4f}, tmax={tmax_global:.4f}")

    all_meta = []
    for csv_path in csv_files:
        meta = convert_csv_to_image_bundle(
            csv_path=csv_path,
            out_dir=out_dir,
            stem=csv_path.stem,
            tmin=tmin_global,
            tmax=tmax_global,
        )
        all_meta.append(meta)
        print(f"[{csv_path.name}] -> {Path(meta['temperature_turbo_png']).name}")

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else out_dir / "batch_csv2image_manifest.json"
    )
    ensure_parent(manifest_path)
    manifest = {
        "csv_dir": str(csv_dir),
        "pattern": args.pattern,
        "count": len(all_meta),
        "global_normalize": bool(args.global_normalize),
        "tmin_used": tmin_global,
        "tmax_used": tmax_global,
        "items": all_meta,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved manifest: {manifest_path}")


def cmd_extract_basecolor(args: argparse.Namespace) -> None:
    """从 GLB 提取 baseColor，并可选输出 UV 线框。"""
    info = extract_basecolor(
        Path(args.glb), Path(args.out_image), material_index=args.material_index
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))

    if args.out_wireframe:
        img = cv2.imread(str(args.out_image), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read extracted texture: {args.out_image}")
        h, w = img.shape[:2]
        render_uv_wireframe(Path(args.glb), Path(args.out_wireframe), width=w, height=h)
        print(f"Saved: {args.out_wireframe}")


def load_rgb_image(path: Path) -> np.ndarray:
    """读取 RGB 图像，失败时抛出异常。"""
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def get_thermal_stems(thermal_dir: Path) -> list[str]:
    """扫描并返回热图文件 stem 列表。"""
    suffix = "_temperature_turbo.png"
    stems = []
    for p in sorted(thermal_dir.glob(f"*{suffix}")):
        name = p.name
        if not name.endswith(suffix):
            continue
        stems.append(name[: -len(suffix)])
    return stems


def infer_dataset_view_name(
    name: str, sibling_names: set[str]
) -> tuple[str, str]:
    """推断视图角色，并把 back/reversed 命名归并到同一对象。"""
    lowered = name.lower()
    if lowered.startswith("back") and len(name) > 4:
        candidate = name[4:]
        if candidate:
            return (candidate if candidate in sibling_names else candidate, "back")

    idx = lowered.find("reversed")
    if idx >= 0:
        candidate = name[:idx] + name[idx + len("reversed") :]
        if candidate:
            return (candidate if candidate in sibling_names else candidate, "back")

    return name, "front"


def find_first_existing_path(candidates: Iterable[Path]) -> Path | None:
    """从候选路径中返回第一个存在的文件。"""
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def resolve_dataset_model_path(
    collection_dir: Path,
    canonical_name: str,
    view_dirs: list[Path],
    models_root: Path | None,
) -> Path | None:
    """按约定查找对象模型(GLB)。"""
    candidates: list[Path] = []
    for view_dir in view_dirs:
        candidates.extend(
            [
                view_dir / "model.glb",
                view_dir / f"{canonical_name}.glb",
                view_dir / "mesh.glb",
            ]
        )

    candidates.extend(
        [
            collection_dir / canonical_name / "model.glb",
            collection_dir / canonical_name / f"{canonical_name}.glb",
            collection_dir / f"{canonical_name}.glb",
        ]
    )

    if models_root is not None:
        candidates.extend(
            [
                models_root / collection_dir.name / f"{canonical_name}.glb",
                models_root / collection_dir.name / canonical_name / "model.glb",
                models_root / canonical_name / "model.glb",
                models_root / f"{canonical_name}.glb",
            ]
        )
    return find_first_existing_path(candidates)


def discover_dataset_objects(
    data_root: Path,
    session_root: Path,
    models_root: Path | None = None,
) -> list[DatasetObject]:
    """扫描数据集目录，按对象归并 front/back 视图。"""
    if not data_root.exists():
        raise ValueError(f"data_root does not exist: {data_root}")

    objects: list[DatasetObject] = []
    for collection_dir in sorted([p for p in data_root.iterdir() if p.is_dir()]):
        capture_dirs = sorted([p for p in collection_dir.iterdir() if p.is_dir()])
        if not capture_dirs:
            continue

        capture_names = {p.name for p in capture_dirs}
        grouped: dict[str, list[tuple[str, Path]]] = defaultdict(list)
        for capture_dir in capture_dirs:
            canonical_name, role = infer_dataset_view_name(capture_dir.name, capture_names)
            grouped[canonical_name].append((role, capture_dir))

        for canonical_name, entries in sorted(grouped.items()):
            object_session_dir = session_root / collection_dir.name / canonical_name
            view_dirs = [path for _, path in entries]
            model_path = resolve_dataset_model_path(
                collection_dir=collection_dir,
                canonical_name=canonical_name,
                view_dirs=view_dirs,
                models_root=models_root,
            )
            dataset_object = DatasetObject(
                collection=collection_dir.name,
                canonical_name=canonical_name,
                display_name=f"{collection_dir.name}/{canonical_name}",
                collection_dir=collection_dir,
                session_dir=object_session_dir,
                model_path=model_path,
            )
            for role, capture_dir in sorted(
                entries, key=lambda item: (0 if item[0] == "front" else 1, item[1].name)
            ):
                view_session_dir = object_session_dir / "views" / capture_dir.name
                dataset_object.views.append(
                    DatasetView(
                        name=capture_dir.name,
                        role=role,
                        capture_dir=capture_dir,
                        thermal_dir=capture_dir / "thermal",
                        rgb_dir=capture_dir / "rgb",
                        meta_dir=capture_dir / "meta",
                        session_dir=view_session_dir,
                        processed_thermal_dir=view_session_dir / "thermal_processed",
                        poses_dir=view_session_dir / "poses",
                        project_dir=view_session_dir / "projected",
                    )
                )
            objects.append(dataset_object)
    return objects


def ensure_dataset_view_processed(
    view: DatasetView, tmin: float | None = None, tmax: float | None = None
) -> list[str]:
    """按需把原始 thermal CSV 转成当前 session 可用的温度图。"""
    csv_paths = sorted(view.thermal_dir.glob("IR_*.csv"))
    if not csv_paths:
        raise ValueError(f"No IR_*.csv found in {view.thermal_dir}")

    view.processed_thermal_dir.mkdir(parents=True, exist_ok=True)
    for csv_path in csv_paths:
        stem = csv_path.stem
        out_npy = view.processed_thermal_dir / f"{stem}_temperature.npy"
        out_turbo = view.processed_thermal_dir / f"{stem}_temperature_turbo.png"
        out_norm = view.processed_thermal_dir / f"{stem}_temperature_norm.png"
        if out_npy.exists() and out_turbo.exists() and out_norm.exists():
            continue
        convert_csv_to_image_bundle(
            csv_path=csv_path,
            out_dir=view.processed_thermal_dir,
            stem=stem,
            tmin=tmin,
            tmax=tmax,
        )
    stems = get_thermal_stems(view.processed_thermal_dir)
    if not stems:
        raise ValueError(f"Failed to build thermal bundle in {view.processed_thermal_dir}")
    return stems


def get_dataset_view_rgb_paths(view: DatasetView) -> list[Path]:
    """返回当前视图可用的 RGB 帧列表。"""
    patterns = ("*.jpg", "*.jpeg", "*.png")
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(sorted(view.rgb_dir.glob(pattern)))
    return sorted(paths)


def prepare_dataset_object_texture(
    obj: DatasetObject, default_texture_size: int
) -> Path:
    """为对象准备 UV 画布；有 baseColor 时提取，没有则退回白底图。"""
    uv_dir = obj.session_dir / "uv"
    uv_dir.mkdir(parents=True, exist_ok=True)
    texture_path = uv_dir / "basecolor.png"
    wireframe_path = uv_dir / "uv_wireframe.png"
    if texture_path.exists():
        return texture_path
    if obj.model_path is None:
        raise ValueError(f"Object has no model: {obj.display_name}")

    try:
        extract_basecolor(obj.model_path, texture_path)
        if not wireframe_path.exists():
            img = cv2.imread(str(texture_path), cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                render_uv_wireframe(obj.model_path, wireframe_path, width=w, height=h)
    except Exception:
        size = max(int(default_texture_size), 256)
        white_rgb = np.full((size, size, 3), 255, dtype=np.uint8)
        save_rgb_image(texture_path, white_rgb)
    return texture_path


def count_saved_object_frames(obj: DatasetObject) -> int:
    """统计对象所有视图下已投影保存的帧数。"""
    total = 0
    for view in obj.views:
        total += len(list(view.project_dir.glob("*_mesh_temperature.npy")))
    return total


def build_dataset_manifest(objects: list[DatasetObject]) -> dict:
    """把扫描到的数据集对象整理成 manifest。"""
    items = []
    for obj in objects:
        items.append(
            {
                "collection": obj.collection,
                "canonical_name": obj.canonical_name,
                "display_name": obj.display_name,
                "session_dir": str(obj.session_dir),
                "model_path": (str(obj.model_path) if obj.model_path else None),
                "view_count": len(obj.views),
                "views": [
                    {
                        "name": view.name,
                        "role": view.role,
                        "capture_dir": str(view.capture_dir),
                        "thermal_dir": str(view.thermal_dir),
                        "rgb_dir": str(view.rgb_dir),
                        "processed_thermal_dir": str(view.processed_thermal_dir),
                        "project_dir": str(view.project_dir),
                    }
                    for view in obj.views
                ],
            }
        )
    return {
        "count": len(items),
        "with_model_count": sum(1 for obj in objects if obj.model_path is not None),
        "items": items,
    }


def filter_dataset_objects(
    objects: list[DatasetObject],
    collection: str | None = None,
    object_filter: str | None = None,
    only_with_model: bool = False,
) -> list[DatasetObject]:
    """按 collection / 名称 / 模型状态过滤数据集对象。"""
    filtered = objects
    if collection:
        filtered = [obj for obj in filtered if obj.collection == collection]
    if object_filter:
        needle = object_filter.lower()
        filtered = [
            obj
            for obj in filtered
            if needle in obj.display_name.lower() or needle in obj.canonical_name.lower()
        ]
    if only_with_model:
        filtered = [obj for obj in filtered if obj.model_path is not None]
    return filtered


def cmd_scan_dataset(args: argparse.Namespace) -> None:
    """扫描数据集并输出 manifest，不启动浏览器界面。"""
    data_root = Path(args.data_root)
    session_root = Path(args.session_root)
    models_root = Path(args.models_root) if args.models_root else None
    session_root.mkdir(parents=True, exist_ok=True)

    objects = discover_dataset_objects(
        data_root=data_root,
        session_root=session_root,
        models_root=models_root,
    )
    objects = filter_dataset_objects(
        objects,
        collection=args.collection,
        object_filter=args.object_filter,
        only_with_model=bool(args.only_with_model),
    )
    if not objects:
        raise ValueError("No dataset objects matched the current filters")

    manifest = build_dataset_manifest(objects)
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else session_root / "dataset_manifest.json"
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved manifest: {manifest_path}")
    print(
        json.dumps(
            {
                "count": manifest["count"],
                "with_model_count": manifest["with_model_count"],
                "data_root": str(data_root),
                "session_root": str(session_root),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def build_sticker_affine(
    source_shape: tuple[int, int], transform: StickerTransform
) -> np.ndarray:
    """根据贴纸参数构造 2D 仿射矩阵。"""
    sh, sw = source_shape
    rad = np.deg2rad(transform.angle_deg)
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    a = transform.scale * c
    b = -transform.scale * s
    c2 = transform.scale * s
    d = transform.scale * c
    cx = sw * 0.5
    cy = sh * 0.5
    tx = transform.center_x - (a * cx + b * cy)
    ty = transform.center_y - (c2 * cx + d * cy)
    m = np.array([[a, b, tx], [c2, d, ty]], dtype=np.float32)
    return m


def render_sticker_overlay(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    transform: StickerTransform,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将热图贴纸仿射到目标图，并返回贴纸图、叠加图和有效掩码。"""
    dh, dw = target_rgb.shape[:2]
    sh, sw = source_rgb.shape[:2]
    m = build_sticker_affine((sh, sw), transform)

    src_f = source_rgb.astype(np.float32)
    tgt_f = target_rgb.astype(np.float32)
    warped_rgb = cv2.warpAffine(
        src_f,
        m,
        (dw, dh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    alpha_src = np.ones((sh, sw), dtype=np.float32)
    warped_alpha = cv2.warpAffine(
        alpha_src,
        m,
        (dw, dh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    eff_alpha = np.clip(warped_alpha * float(transform.opacity), 0.0, 1.0)[:, :, None]
    overlay = np.clip(
        tgt_f * (1.0 - eff_alpha) + warped_rgb * eff_alpha, 0.0, 255.0
    ).astype(np.uint8)
    warped_u8 = np.clip(warped_rgb, 0.0, 255.0).astype(np.uint8)
    mask_u8 = np.clip(warped_alpha * 255.0, 0.0, 255.0).astype(np.uint8)
    return warped_u8, overlay, mask_u8


@dataclass
class MeshProjectionModel:
    """网格投影计算所需的静态数据缓存。"""

    mesh: object
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    face_normals: np.ndarray
    face_colors: np.ndarray
    center: np.ndarray
    extent: float
    texture_rgb: np.ndarray
    intersector: object
    runtime_cache: dict = field(default_factory=dict, repr=False)


@dataclass
class DatasetView:
    """数据集里单个拍摄视图(front/back)的信息。"""

    name: str
    role: str
    capture_dir: Path
    thermal_dir: Path
    rgb_dir: Path
    meta_dir: Path
    session_dir: Path
    processed_thermal_dir: Path
    poses_dir: Path
    project_dir: Path


@dataclass
class DatasetObject:
    """按对象归组后的数据集条目。"""

    collection: str
    canonical_name: str
    display_name: str
    collection_dir: Path
    session_dir: Path
    model_path: Path | None
    views: list[DatasetView] = field(default_factory=list)


@dataclass
class MeshStickerPose:
    """3D 视角和贴纸姿态参数。"""

    camera_yaw_deg: float
    camera_pitch_deg: float
    camera_radius: float
    camera_fov_deg: float
    target_x: float
    target_y: float
    target_z: float
    sticker_center_x: float
    sticker_center_y: float
    sticker_scale: float
    sticker_angle_deg: float
    sticker_opacity: float
    render_width: int
    render_height: int

    @classmethod
    def load(cls, path: Path) -> "MeshStickerPose":
        """从 JSON 加载 3D 投影姿态。"""
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            camera_yaw_deg=float(payload["camera_yaw_deg"]),
            camera_pitch_deg=float(payload["camera_pitch_deg"]),
            camera_radius=float(payload["camera_radius"]),
            camera_fov_deg=float(payload["camera_fov_deg"]),
            target_x=float(payload["target_x"]),
            target_y=float(payload["target_y"]),
            target_z=float(payload["target_z"]),
            sticker_center_x=float(payload["sticker_center_x"]),
            sticker_center_y=float(payload["sticker_center_y"]),
            sticker_scale=float(payload["sticker_scale"]),
            sticker_angle_deg=float(payload["sticker_angle_deg"]),
            sticker_opacity=float(payload["sticker_opacity"]),
            render_width=int(payload["render_width"]),
            render_height=int(payload["render_height"]),
        )

    def save(self, path: Path) -> None:
        """将 3D 投影姿态保存到 JSON。"""
        ensure_parent(path)
        payload = {
            "camera_yaw_deg": self.camera_yaw_deg,
            "camera_pitch_deg": self.camera_pitch_deg,
            "camera_radius": self.camera_radius,
            "camera_fov_deg": self.camera_fov_deg,
            "target_x": self.target_x,
            "target_y": self.target_y,
            "target_z": self.target_z,
            "sticker_center_x": self.sticker_center_x,
            "sticker_center_y": self.sticker_center_y,
            "sticker_scale": self.sticker_scale,
            "sticker_angle_deg": self.sticker_angle_deg,
            "sticker_opacity": self.sticker_opacity,
            "render_width": self.render_width,
            "render_height": self.render_height,
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def as_sticker(self) -> StickerTransform:
        """提取当前姿态中的贴纸参数。"""
        return StickerTransform(
            center_x=self.sticker_center_x,
            center_y=self.sticker_center_y,
            scale=self.sticker_scale,
            angle_deg=self.sticker_angle_deg,
            opacity=self.sticker_opacity,
        )


def load_mesh_projection_model(
    glb_path: Path, texture_image: Path
) -> MeshProjectionModel:
    """加载网格、UV 与纹理信息，构建投影模型。"""
    import trimesh

    mesh = trimesh.load(str(glb_path), force="mesh", process=False, maintain_order=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Failed to load mesh from {glb_path}")
    if getattr(getattr(mesh, "visual", None), "uv", None) is None:
        raise ValueError("Mesh has no UV coordinates (TEXCOORD_0)")

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    uv = np.asarray(mesh.visual.uv, dtype=np.float32)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float32)
    texture_rgb = load_rgb_image(texture_image)
    th, tw = texture_rgb.shape[:2]

    uv_face = uv[faces].mean(axis=1)
    tx = np.clip(np.round(uv_face[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
    ty = np.clip(np.round((1.0 - uv_face[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)
    face_colors = texture_rgb[ty, tx].astype(np.uint8)

    center = np.asarray(mesh.bounding_box.centroid, dtype=np.float32)
    extent = float(np.max(mesh.extents))
    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    return MeshProjectionModel(
        mesh=mesh,
        vertices=vertices,
        faces=faces,
        uv=uv,
        face_normals=face_normals,
        face_colors=face_colors,
        center=center,
        extent=extent,
        texture_rgb=texture_rgb,
        intersector=intersector,
    )


def default_mesh_sticker_pose(
    model: MeshProjectionModel,
    source_shape: tuple[int, int],
    render_w: int,
    render_h: int,
) -> MeshStickerPose:
    """按模型尺寸和窗口大小生成默认 3D 姿态。"""
    sh, sw = source_shape
    scale_guess = min(render_w / max(sw * 3.0, 1.0), render_h / max(sh * 3.0, 1.0))
    return MeshStickerPose(
        camera_yaw_deg=0.0,
        camera_pitch_deg=12.0,
        camera_radius=max(model.extent * 2.2, 0.2),
        camera_fov_deg=45.0,
        target_x=float(model.center[0]),
        target_y=float(model.center[1]),
        target_z=float(model.center[2]),
        sticker_center_x=float(render_w * 0.5),
        sticker_center_y=float(render_h * 0.5),
        sticker_scale=float(max(scale_guess, 0.08)),
        sticker_angle_deg=0.0,
        sticker_opacity=0.7,
        render_width=int(render_w),
        render_height=int(render_h),
    )


def orbit_camera_vectors(
    pose: MeshStickerPose,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """根据轨道相机参数计算相机位置与右/上/前方向向量。"""
    yaw = np.deg2rad(float(pose.camera_yaw_deg))
    pitch = np.deg2rad(float(pose.camera_pitch_deg))
    target = np.array([pose.target_x, pose.target_y, pose.target_z], dtype=np.float32)

    dir_from_target = np.array(
        [
            np.cos(pitch) * np.sin(yaw),
            np.sin(pitch),
            np.cos(pitch) * np.cos(yaw),
        ],
        dtype=np.float32,
    )
    cam_pos = target + float(pose.camera_radius) * dir_from_target
    forward = target - cam_pos
    forward /= max(np.linalg.norm(forward), 1e-8)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-8:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(forward, world_up)
    right /= max(np.linalg.norm(right), 1e-8)
    up = np.cross(right, forward)
    up /= max(np.linalg.norm(up), 1e-8)
    return (
        cam_pos.astype(np.float32),
        right.astype(np.float32),
        up.astype(np.float32),
        forward.astype(np.float32),
    )


def project_vertices_to_screen(
    vertices: np.ndarray,
    pose: MeshStickerPose,
) -> tuple[np.ndarray, np.ndarray]:
    """将 3D 顶点投影到屏幕坐标，并返回深度值。"""
    w = float(pose.render_width)
    h = float(pose.render_height)
    cam_pos, right, up, forward = orbit_camera_vectors(pose)
    rel = vertices - cam_pos[None, :]
    x = rel @ right
    y = rel @ up
    z = rel @ forward

    fovy = np.deg2rad(float(pose.camera_fov_deg))
    tan_y = np.tan(fovy * 0.5)
    tan_x = tan_y * (w / h)
    z_safe = np.maximum(z, 1e-8)
    x_ndc = x / (z_safe * tan_x)
    y_ndc = y / (z_safe * tan_y)
    u = (x_ndc + 1.0) * 0.5 * (w - 1.0)
    v = (1.0 - y_ndc) * 0.5 * (h - 1.0)
    screen = np.column_stack([u, v]).astype(np.float32)
    return screen, z.astype(np.float32)


def render_mesh_preview(
    model: MeshProjectionModel, pose: MeshStickerPose
) -> np.ndarray:
    """以简单光照栅格化方式渲染网格预览图。"""
    h = int(pose.render_height)
    w = int(pose.render_width)
    canvas = np.full((h, w, 3), 18, dtype=np.uint8)
    screen, z = project_vertices_to_screen(model.vertices, pose)
    _, _, _, forward = orbit_camera_vectors(pose)

    face_idx = np.arange(len(model.faces), dtype=np.int32)
    tri_z = z[model.faces]
    valid = np.all(tri_z > 1e-4, axis=1)
    if not np.any(valid):
        return canvas

    order = face_idx[valid]
    depth = tri_z[valid].mean(axis=1)
    order = order[np.argsort(depth)[::-1]]

    for fi in order:
        tri = screen[model.faces[fi]]
        if np.any(np.isnan(tri)):
            continue
        min_xy = np.floor(np.min(tri, axis=0)).astype(np.int32)
        max_xy = np.ceil(np.max(tri, axis=0)).astype(np.int32)
        if max_xy[0] < 0 or max_xy[1] < 0 or min_xy[0] >= w or min_xy[1] >= h:
            continue

        normal = model.face_normals[fi]
        intensity = 0.25 + 0.75 * max(float(np.dot(normal, -forward)), 0.0)
        color = np.clip(
            model.face_colors[fi].astype(np.float32) * intensity, 10.0, 255.0
        ).astype(np.uint8)
        poly = np.round(tri).astype(np.int32)
        cv2.fillConvexPoly(canvas, poly, color.tolist(), lineType=cv2.LINE_AA)

    return canvas


def bilinear_sample_rgb(
    image: np.ndarray, xs: np.ndarray, ys: np.ndarray
) -> np.ndarray:
    """对 RGB 图按浮点坐标执行双线性采样。"""
    h, w = image.shape[:2]
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)

    dx = (xs - x0).astype(np.float32)
    dy = (ys - y0).astype(np.float32)
    wa = (1.0 - dx) * (1.0 - dy)
    wb = dx * (1.0 - dy)
    wc = (1.0 - dx) * dy
    wd = dx * dy

    Ia = image[y0, x0].astype(np.float32)
    Ib = image[y0, x1].astype(np.float32)
    Ic = image[y1, x0].astype(np.float32)
    Id = image[y1, x1].astype(np.float32)
    out = Ia * wa[:, None] + Ib * wb[:, None] + Ic * wc[:, None] + Id * wd[:, None]
    return out


def bilinear_sample_scalar(
    image: np.ndarray, xs: np.ndarray, ys: np.ndarray
) -> np.ndarray:
    """对单通道标量图按浮点坐标执行双线性采样。"""
    h, w = image.shape[:2]
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)

    dx = (xs - x0).astype(np.float32)
    dy = (ys - y0).astype(np.float32)
    wa = (1.0 - dx) * (1.0 - dy)
    wb = dx * (1.0 - dy)
    wc = (1.0 - dx) * dy
    wd = dx * dy

    Ia = image[y0, x0].astype(np.float32)
    Ib = image[y0, x1].astype(np.float32)
    Ic = image[y1, x0].astype(np.float32)
    Id = image[y1, x1].astype(np.float32)
    return Ia * wa + Ib * wb + Ic * wc + Id * wd


def build_world_rays_for_pixels(
    pose: MeshStickerPose, px: np.ndarray, py: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """把屏幕像素坐标转换为世界空间射线。"""
    cam_pos, right, up, forward = orbit_camera_vectors(pose)
    w = float(pose.render_width)
    h = float(pose.render_height)
    fovy = np.deg2rad(float(pose.camera_fov_deg))
    tan_y = np.tan(fovy * 0.5)
    tan_x = tan_y * (w / h)

    x_ndc = ((px.astype(np.float32) + 0.5) / w) * 2.0 - 1.0
    y_ndc = 1.0 - ((py.astype(np.float32) + 0.5) / h) * 2.0
    dirs = (
        x_ndc[:, None] * tan_x * right[None, :]
        + y_ndc[:, None] * tan_y * up[None, :]
        + forward[None, :]
    )
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
    origins = np.repeat(cam_pos[None, :], len(px), axis=0)
    return origins.astype(np.float32), dirs.astype(np.float32)


def try_import_torch():
    """按需导入 torch，不把它变成基础运行时依赖。"""
    try:
        import torch
    except Exception:
        return None
    return torch


def resolve_bake_backend(requested_backend: str) -> str:
    """根据运行环境决定实际使用的 bake 后端。"""
    backend = str(requested_backend or "auto").lower()
    if backend == "cpu":
        return "cpu"

    torch = try_import_torch()
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    if backend == "torch-cuda":
        if torch is None:
            raise RuntimeError(
                "Bake backend 'torch-cuda' requires PyTorch to be installed."
            )
        if not has_cuda:
            raise RuntimeError(
                "Bake backend 'torch-cuda' requires a CUDA-capable NVIDIA GPU."
            )
        return "torch-cuda"

    if backend == "auto" and has_cuda:
        return "torch-cuda"
    return "cpu"


def get_torch_cuda_bake_cache(model: MeshProjectionModel, device: str):
    """把网格三角形数据缓存到 CUDA，避免每次保存都重复上传。"""
    torch = try_import_torch()
    if torch is None:
        raise RuntimeError("PyTorch is not installed.")

    cache_key = ("torch-cuda-bake", str(device))
    cache = model.runtime_cache.get(cache_key)
    if cache is not None:
        return cache

    tri_vertices = model.vertices[model.faces]
    tri_uv = model.uv[model.faces]
    tri_v0 = torch.as_tensor(tri_vertices[:, 0, :], dtype=torch.float32, device=device)
    edge1 = torch.as_tensor(
        tri_vertices[:, 1, :] - tri_vertices[:, 0, :],
        dtype=torch.float32,
        device=device,
    )
    edge2 = torch.as_tensor(
        tri_vertices[:, 2, :] - tri_vertices[:, 0, :],
        dtype=torch.float32,
        device=device,
    )
    tri_uv_t = torch.as_tensor(tri_uv, dtype=torch.float32, device=device)
    cache = {
        "tri_v0": tri_v0.contiguous(),
        "edge1": edge1.contiguous(),
        "edge2": edge2.contiguous(),
        "tri_uv": tri_uv_t.contiguous(),
        "triangle_count": int(tri_vertices.shape[0]),
    }
    model.runtime_cache[cache_key] = cache
    return cache


def intersect_mesh_rays_cpu(
    model: MeshProjectionModel,
    origins: np.ndarray,
    dirs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """使用当前 trimesh CPU intersector 求射线与网格的首次命中。"""
    loc, idx_ray, idx_tri = model.intersector.intersects_location(
        origins, dirs, multiple_hits=False
    )
    if len(idx_ray) == 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.float32),
        )

    import trimesh

    tri_world = model.vertices[model.faces[idx_tri]]
    bary = trimesh.triangles.points_to_barycentric(tri_world, loc).astype(np.float32)
    tri_uv = model.uv[model.faces[idx_tri]]
    uv_hit = np.sum(tri_uv * bary[:, :, None], axis=1).astype(np.float32)
    return idx_ray.astype(np.int64), idx_tri.astype(np.int64), uv_hit


def intersect_mesh_rays_torch_cuda(
    model: MeshProjectionModel,
    origins: np.ndarray,
    dirs: np.ndarray,
    max_pairs: int,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """使用 PyTorch CUDA 对射线和三角形做批量相交。"""
    torch = try_import_torch()
    if torch is None:
        raise RuntimeError("PyTorch is not installed.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for PyTorch.")

    cache = get_torch_cuda_bake_cache(model, device=device)
    tri_v0 = cache["tri_v0"]
    edge1 = cache["edge1"]
    edge2 = cache["edge2"]
    tri_uv = cache["tri_uv"]
    tri_count = int(cache["triangle_count"])
    if tri_count <= 0 or len(origins) == 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.float32),
        )

    max_pairs = max(int(max_pairs), tri_count)
    rays_per_batch = max(1, int(max_pairs // max(tri_count, 1)))
    eps = 1e-7

    origins_t = torch.as_tensor(origins, dtype=torch.float32, device=device)
    dirs_t = torch.as_tensor(dirs, dtype=torch.float32, device=device)

    hit_ray_chunks: list[np.ndarray] = []
    hit_tri_chunks: list[np.ndarray] = []
    hit_uv_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, int(origins_t.shape[0]), rays_per_batch):
            end = min(start + rays_per_batch, int(origins_t.shape[0]))
            o = origins_t[start:end]
            d = dirs_t[start:end]

            pvec = torch.linalg.cross(d[:, None, :], edge2[None, :, :], dim=-1)
            det = torch.sum(edge1[None, :, :] * pvec, dim=-1)
            valid = torch.abs(det) > eps
            inv_det = torch.where(valid, 1.0 / det, torch.zeros_like(det))

            tvec = o[:, None, :] - tri_v0[None, :, :]
            u = torch.sum(tvec * pvec, dim=-1) * inv_det
            valid = valid & (u >= 0.0) & (u <= 1.0)

            qvec = torch.linalg.cross(tvec, edge1[None, :, :], dim=-1)
            v = torch.sum(d[:, None, :] * qvec, dim=-1) * inv_det
            valid = valid & (v >= 0.0) & ((u + v) <= 1.0)

            t = torch.sum(edge2[None, :, :] * qvec, dim=-1) * inv_det
            valid = valid & (t > eps)

            t_masked = torch.where(valid, t, torch.full_like(t, float("inf")))
            min_t, tri_idx = torch.min(t_masked, dim=1)
            hit_mask = torch.isfinite(min_t)
            if not bool(hit_mask.any()):
                continue

            ray_idx_local = torch.nonzero(hit_mask, as_tuple=False).squeeze(1)
            tri_idx_hit = tri_idx[ray_idx_local]
            u_hit = u[ray_idx_local, tri_idx_hit]
            v_hit = v[ray_idx_local, tri_idx_hit]
            w_hit = 1.0 - u_hit - v_hit

            uv_tri = tri_uv[tri_idx_hit]
            uv_hit = (
                uv_tri[:, 0, :] * w_hit[:, None]
                + uv_tri[:, 1, :] * u_hit[:, None]
                + uv_tri[:, 2, :] * v_hit[:, None]
            )

            hit_ray_chunks.append(
                (ray_idx_local + start).detach().cpu().numpy().astype(np.int64)
            )
            hit_tri_chunks.append(tri_idx_hit.detach().cpu().numpy().astype(np.int64))
            hit_uv_chunks.append(uv_hit.detach().cpu().numpy().astype(np.float32))

    if not hit_ray_chunks:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.float32),
        )

    return (
        np.concatenate(hit_ray_chunks, axis=0),
        np.concatenate(hit_tri_chunks, axis=0),
        np.concatenate(hit_uv_chunks, axis=0),
    )


def bake_mesh_projection_to_uv(
    model: MeshProjectionModel,
    pose: MeshStickerPose,
    source_rgb: np.ndarray,
    source_temp: np.ndarray | None,
    ray_step: int = 1,
    max_rays: int | None = None,
    write_opacity: float = 1.0,
    tmin: float | None = None,
    tmax: float | None = None,
    bake_backend: str = "auto",
    bake_max_pairs: int = 4000000,
) -> dict:
    """将视口中的贴纸通过射线投射烘焙到 UV 纹理空间。"""
    total_start = perf_counter()
    vh = int(pose.render_height)
    vw = int(pose.render_width)
    sh, sw = source_rgb.shape[:2]
    sticker = pose.as_sticker()
    m = build_sticker_affine((sh, sw), sticker)
    m_inv = cv2.invertAffineTransform(m)

    warped_mask = cv2.warpAffine(
        np.ones((sh, sw), dtype=np.float32),
        m,
        (vw, vh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    py, px = np.where(warped_mask > 1e-3)
    candidate_full = int(len(px))
    if len(px) == 0:
        raise ValueError("Sticker does not cover viewport; adjust pose/sticker first")
    step = max(int(ray_step), 1)
    px = px[::step]
    py = py[::step]
    candidate_after_step = int(len(px))

    src_x = m_inv[0, 0] * px + m_inv[0, 1] * py + m_inv[0, 2]
    src_y = m_inv[1, 0] * px + m_inv[1, 1] * py + m_inv[1, 2]
    valid_src = (
        (src_x >= 0.0) & (src_x <= (sw - 1)) & (src_y >= 0.0) & (src_y <= (sh - 1))
    )
    px = px[valid_src]
    py = py[valid_src]
    src_x = src_x[valid_src]
    src_y = src_y[valid_src]
    candidate_valid_src = int(len(px))
    if len(px) == 0:
        raise ValueError("No valid source pixels after inverse sticker mapping")

    if max_rays is not None and max_rays > 0 and len(px) > int(max_rays):
        sample_idx = np.linspace(0, len(px) - 1, int(max_rays), dtype=np.int64)
        px = px[sample_idx]
        py = py[sample_idx]
        src_x = src_x[sample_idx]
        src_y = src_y[sample_idx]
    rays_used = int(len(px))

    origins, dirs = build_world_rays_for_pixels(pose, px, py)
    backend_used = resolve_bake_backend(bake_backend)
    intersection_start = perf_counter()
    if backend_used == "torch-cuda":
        torch = try_import_torch()
        assert torch is not None
        torch.cuda.synchronize()
        idx_ray, idx_tri, uv_hit = intersect_mesh_rays_torch_cuda(
            model=model,
            origins=origins,
            dirs=dirs,
            max_pairs=int(bake_max_pairs),
            device="cuda",
        )
        torch.cuda.synchronize()
    else:
        idx_ray, idx_tri, uv_hit = intersect_mesh_rays_cpu(
            model=model,
            origins=origins,
            dirs=dirs,
        )
    intersection_ms = (perf_counter() - intersection_start) * 1000.0
    if len(idx_ray) == 0:
        raise ValueError("No mesh intersections from current camera/sticker pose")

    src_x_hit = src_x[idx_ray]
    src_y_hit = src_y[idx_ray]
    hit_colors = bilinear_sample_rgb(source_rgb, src_x_hit, src_y_hit)
    hit_temps = (
        bilinear_sample_scalar(source_temp, src_x_hit, src_y_hit)
        if source_temp is not None
        else None
    )

    th, tw = model.texture_rgb.shape[:2]
    tx = np.clip(np.round(uv_hit[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
    ty = np.clip(np.round((1.0 - uv_hit[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)

    color_acc = np.zeros((th, tw, 3), dtype=np.float32)
    weight = np.zeros((th, tw), dtype=np.float32)
    for c in range(3):
        np.add.at(color_acc[:, :, c], (ty, tx), hit_colors[:, c])
    np.add.at(weight, (ty, tx), 1.0)

    mask = weight > 0.0
    projected_rgb = np.zeros((th, tw, 3), dtype=np.uint8)
    projected_rgb[mask] = np.clip(
        color_acc[mask] / weight[mask, None], 0.0, 255.0
    ).astype(np.uint8)

    overlay = model.texture_rgb.astype(np.float32).copy()
    op = float(np.clip(write_opacity, 0.0, 1.0))
    overlay[mask] = (
        overlay[mask] * (1.0 - op) + projected_rgb[mask].astype(np.float32) * op
    )
    overlay_u8 = np.clip(overlay, 0.0, 255.0).astype(np.uint8)

    out = {
        "projected_rgb": projected_rgb,
        "overlay_rgb": overlay_u8,
        "mask": mask,
        "coverage_ratio": float(np.count_nonzero(mask) / mask.size),
        "stats": {
            "bake_backend": backend_used,
            "candidate_full": candidate_full,
            "candidate_after_step": candidate_after_step,
            "candidate_valid_src": candidate_valid_src,
            "rays_used": rays_used,
            "hit_count": int(len(idx_ray)),
            "intersection_ms": float(intersection_ms),
        },
    }

    if hit_temps is not None:
        temp_acc = np.zeros((th, tw), dtype=np.float32)
        np.add.at(temp_acc, (ty, tx), hit_temps)
        temp_map = np.full((th, tw), np.nan, dtype=np.float32)
        temp_map[mask] = temp_acc[mask] / weight[mask]
        valid_vals = temp_map[mask]
        if valid_vals.size > 0:
            auto_min = float(np.min(valid_vals))
            auto_max = float(np.max(valid_vals))
        else:
            auto_min = 0.0
            auto_max = 1.0
        tmin_used = auto_min if tmin is None else float(tmin)
        tmax_used = auto_max if tmax is None else float(tmax)
        temp_fill = np.nan_to_num(
            temp_map, nan=tmin_used, posinf=tmax_used, neginf=tmin_used
        )
        norm, tmin_used, tmax_used = normalize_temperature(
            temp_fill, tmin_used, tmax_used
        )
        turbo = colormap_turbo(norm)
        turbo[~mask] = 0
        out.update(
            {
                "temperature_map": temp_map,
                "temperature_turbo": turbo,
                "tmin_used": tmin_used,
                "tmax_used": tmax_used,
                "warped_min": auto_min,
                "warped_max": auto_max,
            }
        )
    out["stats"]["total_bake_ms"] = float((perf_counter() - total_start) * 1000.0)
    return out


def safe_ui_text(text: str, max_len: int = 80) -> str:
    """把非 ASCII 文本转成稳定的 ASCII 预览字符串。"""
    ui = text.encode("unicode_escape").decode("ascii")
    if len(ui) > max_len:
        return ui[: max_len - 3] + "..."
    return ui


def make_placeholder_rgb(
    width: int,
    height: int,
    title: str,
    lines: Iterable[str] | None = None,
    bg: tuple[int, int, int] = (24, 24, 24),
) -> np.ndarray:
    """生成一个简单的占位面板。"""
    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    cv2.putText(
        canvas,
        safe_ui_text(title, 48),
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    if lines:
        y = 84
        for line in lines:
            cv2.putText(
                canvas,
                safe_ui_text(line, 72),
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            y += 30
    return canvas


def load_optional_rgb_image(path: Path | None) -> np.ndarray | None:
    """读取可选图片路径，不存在时返回 None。"""
    if path is None or not path.exists():
        return None
    return load_rgb_image(path)


def finalize_dataset_object(
    obj: DatasetObject,
    fill_kernel: int,
    thermal_alpha: float,
    tmin: float | None,
    tmax: float | None,
    use_uv1: bool,
) -> dict:
    """把当前对象全部 front/back 视图的投影结果合成最终 GLB。"""
    if obj.model_path is None:
        raise ValueError(f"Object has no model: {obj.display_name}")

    final_dir = obj.session_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    views_root = obj.session_dir / "views"
    final_uv = compose_final_uv_temperature(
        project_dir=views_root,
        pattern="**/*_mesh_temperature.npy",
        fill_kernel=fill_kernel,
        thermal_alpha=thermal_alpha,
        tmin=tmin,
        tmax=tmax,
    )

    white_uv_path = final_dir / "white_uv.png"
    thermal_uv_path = final_dir / "temperature_uv_overlay.png"
    preview_uv_path = final_dir / "temperature_uv_filled_turbo.png"
    temperature_npy_path = final_dir / "temperature_uv_filled.npy"
    output_glb = final_dir / f"{obj.canonical_name}_white_thermal.glb"

    save_rgb_image(white_uv_path, final_uv["white_rgb"])
    save_rgba_image(thermal_uv_path, final_uv["thermal_rgba"])
    save_rgb_image(preview_uv_path, final_uv["preview_rgb"])
    np.save(temperature_npy_path, final_uv["filled_temperature"])

    glb_info = write_white_thermal_dual_layer_glb(
        input_glb=obj.model_path,
        white_texture=white_uv_path,
        thermal_texture=thermal_uv_path,
        output_glb=output_glb,
        use_uv1=use_uv1,
    )
    info = {
        **glb_info,
        "object": obj.display_name,
        "frame_count": final_uv["frame_count"],
        "temperature_npy": str(temperature_npy_path),
        "temperature_preview": str(preview_uv_path),
        "known_ratio": final_uv["known_ratio"],
        "alpha_ratio": final_uv["alpha_ratio"],
        "fill_kernel": int(fill_kernel),
        "thermal_alpha": float(thermal_alpha),
        "tmin_used": final_uv["tmin_used"],
        "tmax_used": final_uv["tmax_used"],
    }
    (final_dir / "finalize_manifest.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return info


def guess_image_mime(image_path: Path) -> str:
    """根据图像后缀推断 MIME 类型。"""
    suffix = image_path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    raise ValueError(f"Unsupported image type: {image_path}")


def append_texture_file_to_gltf(
    gltf: GLTF2, blob: bytearray, image_path: Path
) -> tuple[bytearray, int]:
    """把图片文件嵌入 GLB，并返回新的 texture 索引。"""
    data = image_path.read_bytes()
    mime = guess_image_mime(image_path)
    blob, offset, length = append_binary_chunk(blob, data)
    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=offset, byteLength=length))
    gltf.images.append(GLTFImage(bufferView=len(gltf.bufferViews) - 1, mimeType=mime))
    sampler_index = 0 if getattr(gltf, "samplers", None) else None
    gltf.textures.append(Texture(source=len(gltf.images) - 1, sampler=sampler_index))
    return blob, len(gltf.textures) - 1


def ensure_requested_uv_channel(gltf: GLTF2, tex_coord: int) -> None:
    """当请求 UV1 时，把 UV0 暴露为 UV1 供材质使用。"""
    if tex_coord != 1:
        return
    for mesh in gltf.meshes or []:
        for prim in mesh.primitives or []:
            if (
                prim.attributes.TEXCOORD_0 is not None
                and prim.attributes.TEXCOORD_1 is None
            ):
                prim.attributes.TEXCOORD_1 = prim.attributes.TEXCOORD_0


def make_textured_material(
    name: str,
    texture_index: int,
    tex_coord: int,
    alpha_mode: str = "OPAQUE",
) -> Material:
    """构建一个绑定 UV 贴图的基础材质。"""
    return Material(
        name=name,
        pbrMetallicRoughness=PbrMetallicRoughness(
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            baseColorTexture=TextureInfo(index=texture_index, texCoord=tex_coord),
            metallicFactor=0.0,
            roughnessFactor=1.0,
        ),
        emissiveFactor=[0.0, 0.0, 0.0],
        alphaMode=alpha_mode,
        doubleSided=True,
    )


def write_white_thermal_dual_layer_glb(
    input_glb: Path,
    white_texture: Path,
    thermal_texture: Path,
    output_glb: Path,
    use_uv1: bool = False,
) -> dict:
    """输出白膜底材 + 热图层的双层 GLB。"""
    gltf = GLTF2().load_binary(str(input_glb))
    if not gltf.meshes:
        raise ValueError("GLB has no meshes")
    if not gltf.buffers:
        raise ValueError("GLB has no buffer")

    if gltf.bufferViews is None:
        gltf.bufferViews = []
    if gltf.images is None:
        gltf.images = []
    if gltf.textures is None:
        gltf.textures = []
    if gltf.materials is None:
        gltf.materials = []

    blob = bytearray(gltf.binary_blob())
    blob, white_tex_index = append_texture_file_to_gltf(gltf, blob, white_texture)
    blob, thermal_tex_index = append_texture_file_to_gltf(gltf, blob, thermal_texture)

    tex_coord = 1 if use_uv1 else 0
    ensure_requested_uv_channel(gltf, tex_coord)

    white_material = make_textured_material(
        name="WhiteBaseUV",
        texture_index=white_tex_index,
        tex_coord=tex_coord,
        alpha_mode="OPAQUE",
    )
    thermal_material = make_textured_material(
        name="ThermalUV",
        texture_index=thermal_tex_index,
        tex_coord=tex_coord,
        alpha_mode="BLEND",
    )

    if gltf.materials:
        gltf.materials[0] = white_material
        white_material_index = 0
    else:
        gltf.materials.append(white_material)
        white_material_index = 0

    gltf.materials.append(thermal_material)
    thermal_material_index = len(gltf.materials) - 1

    for mesh in gltf.meshes:
        original_prims = list(mesh.primitives or [])
        overlay_prims = []
        for prim in original_prims:
            prim.material = white_material_index
            overlay = copy.deepcopy(prim)
            overlay.material = thermal_material_index
            overlay_prims.append(overlay)
        mesh.primitives = original_prims + overlay_prims

    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    ensure_parent(output_glb)
    gltf.save_binary(str(output_glb))

    return {
        "output_glb": str(output_glb),
        "white_texture": str(white_texture),
        "thermal_texture": str(thermal_texture),
        "white_texture_index": white_tex_index,
        "thermal_texture_index": thermal_tex_index,
        "white_material_index": white_material_index,
        "thermal_material_index": thermal_material_index,
        "texCoord": tex_coord,
    }


def compose_final_uv_temperature(
    project_dir: Path,
    pattern: str,
    fill_kernel: int,
    thermal_alpha: float,
    tmin: float | None,
    tmax: float | None,
) -> dict:
    """从批量投影温度结果合成最终 UV 温度图和透明热图层。"""
    temp_paths = sorted(project_dir.glob(pattern))
    if not temp_paths:
        raise ValueError(f"No files matched {pattern} in {project_dir}")

    stack = np.stack([np.load(path).astype(np.float32) for path in temp_paths], axis=0)
    valid = ~np.isnan(stack)
    any_valid = np.any(valid, axis=0)
    if not np.any(any_valid):
        raise ValueError(f"All projected temperature maps are NaN in {project_dir}")

    observed = np.max(np.where(valid, stack, -np.inf), axis=0).astype(np.float32)
    observed[~any_valid] = np.nan
    known = ~np.isnan(observed)

    filled = observed.copy()
    missing = ~known
    if np.any(missing):
        _, (iy, ix) = ndimage.distance_transform_edt(missing, return_indices=True)
        filled[missing] = filled[iy[missing], ix[missing]]

    kernel = max(int(fill_kernel), 1)
    if kernel > 1:
        expanded = ndimage.maximum_filter(filled, size=kernel, mode="nearest")
        filled[known] = np.maximum(expanded[known], observed[known])
        filled[missing] = expanded[missing]
        alpha_mask = (
            ndimage.maximum_filter(known.astype(np.uint8), size=kernel, mode="nearest")
            > 0
        )
    else:
        alpha_mask = known.copy()

    valid_values = observed[known]
    tmin_used = float(np.min(valid_values)) if tmin is None else float(tmin)
    tmax_used = float(np.max(valid_values)) if tmax is None else float(tmax)
    norm, tmin_used, tmax_used = normalize_temperature(filled, tmin_used, tmax_used)
    preview_rgb = colormap_turbo(norm)

    alpha_scale = float(np.clip(thermal_alpha, 0.0, 1.0))
    alpha_u8 = np.where(
        alpha_mask,
        int(round(alpha_scale * 255.0)),
        0,
    ).astype(np.uint8)

    thermal_rgba = np.zeros((preview_rgb.shape[0], preview_rgb.shape[1], 4), dtype=np.uint8)
    thermal_rgba[:, :, :3] = preview_rgb
    thermal_rgba[:, :, 3] = alpha_u8

    white_rgb = np.full_like(preview_rgb, 255, dtype=np.uint8)
    return {
        "frame_count": len(temp_paths),
        "temperature_paths": [str(path) for path in temp_paths],
        "filled_temperature": filled.astype(np.float32),
        "preview_rgb": preview_rgb,
        "thermal_rgba": thermal_rgba,
        "white_rgb": white_rgb,
        "known_ratio": float(np.count_nonzero(known) / known.size),
        "alpha_ratio": float(np.count_nonzero(alpha_mask) / alpha_mask.size),
        "tmin_used": tmin_used,
        "tmax_used": tmax_used,
    }


def cmd_finalize_glb(args: argparse.Namespace) -> None:
    """从投影温度结果直接生成最终 UV 与白膜双层 GLB。"""
    input_glb = Path(args.input_glb)
    project_dir = Path(args.project_dir)
    output_glb = Path(args.output_glb)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else output_glb.parent / f"{output_glb.stem}_assets"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    final_uv = compose_final_uv_temperature(
        project_dir=project_dir,
        pattern=args.pattern,
        fill_kernel=int(args.fill_kernel),
        thermal_alpha=float(args.thermal_alpha),
        tmin=args.tmin,
        tmax=args.tmax,
    )

    white_uv_path = out_dir / "white_uv.png"
    thermal_uv_path = out_dir / "temperature_uv_overlay.png"
    preview_uv_path = out_dir / "temperature_uv_filled_turbo.png"
    temperature_npy_path = out_dir / "temperature_uv_filled.npy"

    save_rgb_image(white_uv_path, final_uv["white_rgb"])
    save_rgba_image(thermal_uv_path, final_uv["thermal_rgba"])
    save_rgb_image(preview_uv_path, final_uv["preview_rgb"])
    np.save(temperature_npy_path, final_uv["filled_temperature"])

    glb_info = write_white_thermal_dual_layer_glb(
        input_glb=input_glb,
        white_texture=white_uv_path,
        thermal_texture=thermal_uv_path,
        output_glb=output_glb,
        use_uv1=bool(args.use_uv1),
    )

    print(
        json.dumps(
            {
                **glb_info,
                "project_dir": str(project_dir),
                "frame_count": final_uv["frame_count"],
                "temperature_npy": str(temperature_npy_path),
                "temperature_preview": str(preview_uv_path),
                "known_ratio": final_uv["known_ratio"],
                "alpha_ratio": final_uv["alpha_ratio"],
                "fill_kernel": int(args.fill_kernel),
                "thermal_alpha": float(args.thermal_alpha),
                "tmin_used": final_uv["tmin_used"],
                "tmax_used": final_uv["tmax_used"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_serve_web_ui(args: argparse.Namespace) -> None:
    """启动浏览器端 canvas UI。"""
    app_path = Path(__file__).resolve().with_name("thermal_uv_web.py")
    if not app_path.exists():
        raise ValueError(f"Web UI app not found: {app_path}")

    cmd = [
        sys.executable,
        str(app_path),
        "--host",
        args.host,
        "--port",
        str(int(args.port)),
    ]
    cmd.extend(["--data-root", args.data_root])
    cmd.extend(["--session-root", args.session_root])
    if args.models_root:
        cmd.extend(["--models-root", args.models_root])
    if args.collection:
        cmd.extend(["--collection", args.collection])
    if args.object_filter:
        cmd.extend(["--object-filter", args.object_filter])
    if args.start_object:
        cmd.extend(["--start-object", args.start_object])
    if args.only_with_model:
        cmd.append("--only-with-model")
    cmd.extend(["--render-width", str(int(args.render_width))])
    cmd.extend(["--render-height", str(int(args.render_height))])
    cmd.extend(["--render-backend", args.render_backend])
    cmd.extend(["--bake-backend", args.bake_backend])
    cmd.extend(["--bake-max-pairs", str(int(args.bake_max_pairs))])
    cmd.extend(["--ray-step", str(int(args.ray_step))])
    cmd.extend(["--max-rays", str(int(args.max_rays))])
    cmd.extend(["--write-opacity", str(float(args.write_opacity))])
    cmd.extend(["--default-texture-size", str(int(args.default_texture_size))])
    cmd.extend(["--fill-kernel", str(int(args.fill_kernel))])
    cmd.extend(["--thermal-alpha", str(float(args.thermal_alpha))])
    if args.use_uv1:
        cmd.append("--use-uv1")
    if args.tmin is not None:
        cmd.extend(["--tmin", str(float(args.tmin))])
    if args.tmax is not None:
        cmd.extend(["--tmax", str(float(args.tmax))])

    print(f"Launching canvas web UI at http://{args.host}:{int(args.port)}")
    print(" ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nWeb UI stopped.")


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    p = argparse.ArgumentParser(
        description="Thermal-to-UV tools for dataset scan, browser alignment, and GLB export"
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_batch_csv = sub.add_parser(
        "batch-csv2image",
        help="Recommended: batch parse IR csv files and export temperature maps",
    )
    p_batch_csv.add_argument(
        "--csv-dir", required=True, help="Directory with IR_XXXXX.csv files"
    )
    p_batch_csv.add_argument("--pattern", default="IR_*.csv", help="CSV glob pattern")
    p_batch_csv.add_argument("--out-dir", required=True, help="Output directory")
    p_batch_csv.add_argument(
        "--tmin", type=float, default=None, help="Fixed normalization min"
    )
    p_batch_csv.add_argument(
        "--tmax", type=float, default=None, help="Fixed normalization max"
    )
    p_batch_csv.add_argument(
        "--global-normalize",
        action="store_true",
        help="Compute one global min/max across all CSV and use it for every frame",
    )
    p_batch_csv.add_argument(
        "--manifest", default=None, help="Optional manifest json output path"
    )
    p_batch_csv.set_defaults(func=cmd_batch_csv2image)

    p_ext = sub.add_parser(
        "extract-basecolor",
        help="Extract the mesh UV texture that will be used as the alignment canvas",
    )
    p_ext.add_argument("--glb", required=True, help="Input GLB path")
    p_ext.add_argument("--out-image", required=True, help="Output texture image path")
    p_ext.add_argument(
        "--material-index", type=int, default=0, help="Material index (default: 0)"
    )
    p_ext.add_argument(
        "--out-wireframe",
        default=None,
        help="Optional UV wireframe image path (same resolution as extracted texture)",
    )
    p_ext.set_defaults(func=cmd_extract_basecolor)

    p_scan = sub.add_parser(
        "scan-dataset",
        help="Scan the dataset, group front/back captures, and write a manifest without opening any GUI",
    )
    p_scan.add_argument("--data-root", default="data/Data_Mar27", help="Dataset root")
    p_scan.add_argument(
        "--session-root",
        default="runs/dataset_sessions",
        help="Output root for session assets and dataset manifest",
    )
    p_scan.add_argument(
        "--models-root",
        default=None,
        help="Optional external models root; searched in addition to per-object folders",
    )
    p_scan.add_argument(
        "--collection",
        default=None,
        help="Optional exact collection name filter",
    )
    p_scan.add_argument(
        "--object-filter",
        default=None,
        help="Optional substring filter on object display name",
    )
    p_scan.add_argument(
        "--only-with-model",
        action="store_true",
        help="Only keep objects that already have a discoverable GLB model",
    )
    p_scan.add_argument(
        "--manifest",
        default=None,
        help="Optional dataset manifest output path",
    )
    p_scan.set_defaults(func=cmd_scan_dataset)

    p_web = sub.add_parser(
        "serve-web-ui",
        help="Launch the browser canvas UI for dataset/object thermal UV mapping",
    )
    p_web.add_argument("--data-root", default="data/Data_Mar27", help="Dataset root")
    p_web.add_argument(
        "--session-root",
        default="runs/dataset_sessions",
        help="Output root for session assets and finalized GLBs",
    )
    p_web.add_argument(
        "--models-root",
        default=None,
        help="Optional external models root; searched in addition to per-object folders",
    )
    p_web.add_argument(
        "--collection",
        default=None,
        help="Optional exact collection name filter",
    )
    p_web.add_argument(
        "--object-filter",
        default=None,
        help="Optional substring filter on object display name",
    )
    p_web.add_argument(
        "--start-object",
        default=None,
        help="Optional substring used to pick the initial object in the web UI",
    )
    p_web.add_argument(
        "--only-with-model",
        action="store_true",
        help="Only show objects that already have a discoverable GLB model",
    )
    p_web.add_argument("--host", default="127.0.0.1", help="Web UI host")
    p_web.add_argument("--port", type=int, default=8501, help="Web UI port")
    p_web.add_argument("--render-width", type=int, default=960, help="3D preview width")
    p_web.add_argument("--render-height", type=int, default=640, help="3D preview height")
    p_web.add_argument(
        "--render-backend",
        choices=["auto", "cpu", "pyrender"],
        default="auto",
        help="Preview renderer backend: auto tries pyrender/OpenGL first, then falls back to CPU",
    )
    p_web.add_argument(
        "--bake-backend",
        choices=["auto", "cpu", "torch-cuda"],
        default="auto",
        help="UV bake backend used when saving a frame: auto prefers PyTorch CUDA on NVIDIA, then falls back to CPU",
    )
    p_web.add_argument(
        "--bake-max-pairs",
        type=int,
        default=4000000,
        help="Maximum ray-triangle pairs per CUDA batch when using torch-cuda bake",
    )
    p_web.add_argument("--ray-step", type=int, default=2, help="Ray sampling step when saving a frame")
    p_web.add_argument(
        "--max-rays",
        type=int,
        default=120000,
        help="Maximum rays per saved frame (<=0 means unlimited)",
    )
    p_web.add_argument("--write-opacity", type=float, default=1.0, help="Overlay blend opacity")
    p_web.add_argument(
        "--default-texture-size",
        type=int,
        default=2048,
        help="Fallback white UV canvas size when a model has no baseColor texture",
    )
    p_web.add_argument(
        "--fill-kernel",
        type=int,
        default=25,
        help="Neighborhood size used when finalizing an object to a GLB",
    )
    p_web.add_argument(
        "--thermal-alpha",
        type=float,
        default=0.9,
        help="Thermal layer alpha used when finalizing an object to a GLB",
    )
    p_web.add_argument(
        "--use-uv1",
        action="store_true",
        help="Bind finalized white/thermal textures to UV1 instead of UV0",
    )
    p_web.add_argument(
        "--tmin",
        type=float,
        default=None,
        help="Optional fixed color-map minimum for temperature previews",
    )
    p_web.add_argument(
        "--tmax",
        type=float,
        default=None,
        help="Optional fixed color-map maximum for temperature previews",
    )
    p_web.set_defaults(func=cmd_serve_web_ui)

    p_finalize = sub.add_parser(
        "finalize-glb",
        help="Recommended: compose final UV heatmap and export white+thermal dual-layer GLB",
    )
    p_finalize.add_argument("--input-glb", required=True, help="Input GLB")
    p_finalize.add_argument(
        "--project-dir",
        required=True,
        help="Directory containing saved *_mesh_temperature.npy projection outputs",
    )
    p_finalize.add_argument("--output-glb", required=True, help="Output GLB")
    p_finalize.add_argument(
        "--out-dir",
        default=None,
        help="Optional directory for generated UV assets (defaults to <output_glb stem>_assets)",
    )
    p_finalize.add_argument(
        "--pattern",
        default="*_mesh_temperature.npy",
        help="Glob pattern for projected temperature npy files",
    )
    p_finalize.add_argument(
        "--fill-kernel",
        type=int,
        default=25,
        help="Neighborhood size used to fill small UV holes",
    )
    p_finalize.add_argument(
        "--thermal-alpha",
        type=float,
        default=0.9,
        help="Alpha applied to the thermal UV layer (0~1)",
    )
    p_finalize.add_argument(
        "--use-uv1",
        action="store_true",
        help="Expose TEXCOORD_1 and bind the generated textures to UV1",
    )
    p_finalize.add_argument(
        "--tmin",
        type=float,
        default=None,
        help="Optional fixed color-map minimum for the final thermal preview",
    )
    p_finalize.add_argument(
        "--tmax",
        type=float,
        default=None,
        help="Optional fixed color-map maximum for the final thermal preview",
    )
    p_finalize.set_defaults(func=cmd_finalize_glb)

    return p


def main() -> None:
    """脚本入口。"""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
