#!/usr/bin/env python3
"""
Upsample thermal temperature maps.

Input:
- Directory with *_temperature.npy files (e.g., from batch-csv2image).

Output for each frame:
- *_temperature.npy
- *_temperature_norm.png
- *_temperature_turbo.png
- *_temperature_meta.json

Example:
python3 tools/thermal_upsample.py \
  --input-dir output_kettle/thermal_all \
  --pattern "*_temperature.npy" \
  --target-glb kettle.glb \
  --out-dir output_kettle/thermal_all_upsampled \
  --fit-mode inside \
  --method lanczos \
  --sharpen-amount 0.35 \
  --preserve-range \
  --poses-in output_kettle/mesh_project/poses \
  --poses-out output_kettle/mesh_project/poses_upsampled
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from pygltflib import GLTF2
from scipy import ndimage


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_gray_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def _guess_mime_from_name(name: str) -> str:
    s = name.lower()
    if s.endswith(".png"):
        return "image/png"
    if s.endswith(".jpg") or s.endswith(".jpeg"):
        return "image/jpeg"
    return "application/octet-stream"


def _resolve_gltf_image_bytes(gltf: GLTF2, glb_path: Path, image_index: int) -> tuple[bytes, str]:
    image = gltf.images[image_index]
    if image.uri:
        uri = image.uri
        if uri.startswith("data:"):
            header, b64 = uri.split(",", 1)
            mime = header.split(";")[0].split(":")[1]
            return base64.b64decode(b64), mime
        img_path = (glb_path.parent / uri).resolve()
        return img_path.read_bytes(), _guess_mime_from_name(uri)
    if image.bufferView is not None:
        blob = gltf.binary_blob()
        bv = gltf.bufferViews[image.bufferView]
        start = bv.byteOffset or 0
        end = start + bv.byteLength
        data = blob[start:end]
        return data, (image.mimeType or "application/octet-stream")
    raise ValueError(f"Image {image_index} has neither uri nor bufferView")


def get_target_shape_from_glb(glb_path: Path, material_index: int = 0) -> tuple[int, int]:
    gltf = GLTF2().load_binary(str(glb_path))
    if not gltf.materials:
        raise ValueError(f"GLB has no materials: {glb_path}")
    if material_index < 0 or material_index >= len(gltf.materials):
        raise ValueError(f"material_index out of range: {material_index}")

    mat = gltf.materials[material_index]
    pbr = mat.pbrMetallicRoughness
    if pbr is None or pbr.baseColorTexture is None:
        raise ValueError(f"Material {material_index} has no baseColorTexture")
    tex_index = pbr.baseColorTexture.index
    img_index = gltf.textures[tex_index].source
    if img_index is None:
        raise ValueError("Texture source image is None")
    img_bytes, _ = _resolve_gltf_image_bytes(gltf, glb_path, img_index)

    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Failed to decode baseColor image bytes from GLB")
    h, w = img.shape[:2]
    return int(h), int(w)


def get_target_shape(args: argparse.Namespace) -> tuple[int, int]:
    if args.target_glb:
        return get_target_shape_from_glb(Path(args.target_glb), material_index=int(args.target_material_index))
    if args.target_image:
        img = cv2.imread(str(args.target_image), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read target image: {args.target_image}")
        h, w = img.shape[:2]
        return int(h), int(w)
    if args.target_height is None or args.target_width is None:
        raise ValueError("Provide --target-glb / --target-image / or both --target-width/--target-height")
    return int(args.target_height), int(args.target_width)


def compute_resized_shape(
    src_h: int,
    src_w: int,
    target_h: int,
    target_w: int,
    stretch: bool,
    fit_mode: str,
) -> tuple[int, int, float, float]:
    if stretch:
        sx = float(target_w) / float(max(src_w, 1))
        sy = float(target_h) / float(max(src_h, 1))
        return int(target_h), int(target_w), sx, sy

    if fit_mode == "inside":
        s = min(float(target_w) / float(max(src_w, 1)), float(target_h) / float(max(src_h, 1)))
    elif fit_mode == "width":
        s = float(target_w) / float(max(src_w, 1))
    else:  # height
        s = float(target_h) / float(max(src_h, 1))
    s = max(s, 1e-8)
    out_w = max(1, int(round(src_w * s)))
    out_h = max(1, int(round(src_h * s)))
    return out_h, out_w, s, s


def interp_flag(method: str) -> int:
    table = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
        "area": cv2.INTER_AREA,
    }
    return table[method]


def normalize_temperature(arr: np.ndarray, tmin: float | None, tmax: float | None) -> tuple[np.ndarray, float, float]:
    if tmin is None:
        tmin = float(np.nanmin(arr))
    if tmax is None:
        tmax = float(np.nanmax(arr))
    if tmax <= tmin:
        tmax = tmin + 1e-6
    norm = np.clip((arr - tmin) / (tmax - tmin), 0.0, 1.0)
    return norm, float(tmin), float(tmax)


def colormap_turbo(norm_2d: np.ndarray) -> np.ndarray:
    u8 = np.clip(norm_2d * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    ensure_parent(path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise ValueError(f"Failed to write image: {path}")


def fill_nan_nearest(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32, copy=True)
    miss = np.isnan(arr)
    if not np.any(miss):
        return arr
    if np.all(miss):
        raise ValueError("Input array is all-NaN")
    _, (iy, ix) = ndimage.distance_transform_edt(miss, return_indices=True)
    arr[miss] = arr[iy[miss], ix[miss]]
    return arr


def upsample_temperature(
    arr: np.ndarray,
    out_h: int,
    out_w: int,
    method: str,
    sharpen_amount: float,
    sharpen_sigma: float,
    guide_gray: np.ndarray | None,
    guide_gain: float,
) -> np.ndarray:
    arr = fill_nan_nearest(arr)
    base = cv2.resize(arr, (out_w, out_h), interpolation=interp_flag(method)).astype(np.float32)

    if sharpen_amount > 0.0:
        blur = cv2.GaussianBlur(base, ksize=(0, 0), sigmaX=sharpen_sigma, sigmaY=sharpen_sigma)
        base = base + float(sharpen_amount) * (base - blur)

    if guide_gray is not None and guide_gain > 0.0:
        g = cv2.resize(guide_gray, (out_w, out_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        g_low = cv2.GaussianBlur(g, ksize=(0, 0), sigmaX=2.0, sigmaY=2.0)
        g_hp = g - g_low
        g_std = float(np.std(g_hp))
        if g_std > 1e-6:
            g_hp = g_hp / g_std
            rng = float(np.nanmax(base) - np.nanmin(base))
            base = base + g_hp * (float(guide_gain) * rng * 0.02)

    return base.astype(np.float32)


def stem_from_temperature_npy(path: Path) -> str:
    if path.name.endswith("_temperature.npy"):
        return path.name[: -len("_temperature.npy")]
    return path.stem


def rescale_pose_dir(poses_in: Path, poses_out: Path, resize_info: dict[str, tuple[int, int, int, int]]) -> None:
    poses_out.mkdir(parents=True, exist_ok=True)
    count = 0
    for stem, (src_h, src_w, out_h, out_w) in resize_info.items():
        in_pose = poses_in / f"{stem}_pose.json"
        if not in_pose.exists():
            continue
        payload = json.loads(in_pose.read_text(encoding="utf-8"))
        sx = float(out_w) / float(max(src_w, 1))
        sy = float(out_h) / float(max(src_h, 1))
        if abs(sx - sy) > 1e-6:
            raise ValueError(
                f"Pose rescale only supports isotropic resize; got sx={sx:.6f}, sy={sy:.6f} for {stem}"
            )
        # keep projected sticker footprint unchanged after source resolution scaling
        payload["sticker_scale"] = float(payload["sticker_scale"]) / sx
        out_pose = poses_out / in_pose.name
        out_pose.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        count += 1
    print(f"Rescaled poses: {count} -> {poses_out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Upsample thermal *_temperature.npy to UV-like resolution")
    p.add_argument("--input-dir", required=True, help="Directory containing *_temperature.npy")
    p.add_argument("--pattern", default="*_temperature.npy", help="File glob pattern")
    p.add_argument("--out-dir", required=True, help="Output directory")

    p.add_argument("--target-glb", default=None, help="Read target texture size from GLB baseColor")
    p.add_argument("--target-material-index", type=int, default=0, help="Material index for --target-glb")
    p.add_argument("--target-image", default=None, help="Use this image size as target resolution")
    p.add_argument("--target-width", type=int, default=None, help="Target width (if no --target-image)")
    p.add_argument("--target-height", type=int, default=None, help="Target height (if no --target-image)")
    p.add_argument(
        "--fit-mode",
        choices=["inside", "width", "height"],
        default="inside",
        help="How to fit source into target when keep aspect",
    )
    p.add_argument(
        "--stretch",
        action="store_true",
        help="Allow non-uniform stretch to exact target size (default: keep aspect)",
    )

    p.add_argument(
        "--method",
        choices=["nearest", "linear", "cubic", "lanczos", "area"],
        default="lanczos",
        help="Upsample interpolation method",
    )
    p.add_argument("--sharpen-amount", type=float, default=0.0, help="Unsharp amount, e.g. 0.2~0.6")
    p.add_argument("--sharpen-sigma", type=float, default=1.2, help="Unsharp Gaussian sigma")
    p.add_argument("--guide-image", default=None, help="Optional guidance image for detail injection")
    p.add_argument("--guide-gain", type=float, default=0.0, help="Guidance detail gain (0 disables)")

    p.add_argument("--tmin", type=float, default=None, help="Color map min")
    p.add_argument("--tmax", type=float, default=None, help="Color map max")
    p.add_argument("--global-normalize", action="store_true", help="Use one global tmin/tmax for all frames")
    p.add_argument("--preserve-range", action="store_true", help="Clip output to each source frame min/max")
    p.add_argument("--poses-in", default=None, help="Optional input pose dir to rescale sticker_scale")
    p.add_argument("--poses-out", default=None, help="Optional output pose dir after rescaling")
    p.add_argument("--limit", type=int, default=0, help="Only process first N files (0=all)")
    p.add_argument("--manifest", default=None, help="Output manifest path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob(args.pattern))
    if not files:
        raise ValueError(f"No files matched: dir={input_dir} pattern={args.pattern}")
    if args.limit > 0:
        files = files[: int(args.limit)]

    target_h, target_w = get_target_shape(args)
    if args.target_glb:
        print(
            f"Target from GLB: {args.target_glb} material={args.target_material_index} -> {target_h}x{target_w}"
        )
    elif args.target_image:
        print(f"Target from image: {args.target_image} -> {target_h}x{target_w}")
    else:
        print(f"Target from args: {target_h}x{target_w}")

    if args.stretch:
        print("Resize mode: stretch (may change aspect ratio)")
    else:
        print(f"Resize mode: keep-aspect fit={args.fit_mode}")

    if bool(args.poses_in) ^ bool(args.poses_out):
        raise ValueError("--poses-in and --poses-out must be set together")

    guide_gray = load_gray_image(Path(args.guide_image)) if args.guide_image else None

    tmin_global = args.tmin
    tmax_global = args.tmax
    if args.global_normalize and (tmin_global is None or tmax_global is None):
        mins: list[float] = []
        maxs: list[float] = []
        for p in files:
            arr = np.load(p).astype(np.float32)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                continue
            mins.append(float(np.min(arr)))
            maxs.append(float(np.max(arr)))
        if not mins:
            raise ValueError("All input files are empty/non-finite")
        if tmin_global is None:
            tmin_global = min(mins)
        if tmax_global is None:
            tmax_global = max(maxs)
        print(f"Global normalize range: tmin={tmin_global:.6f}, tmax={tmax_global:.6f}")

    items = []
    resize_info: dict[str, tuple[int, int, int, int]] = {}
    for i, p in enumerate(files, start=1):
        src = np.load(p).astype(np.float32)
        src_h, src_w = src.shape[:2]
        src_min = float(np.nanmin(src))
        src_max = float(np.nanmax(src))
        out_h, out_w, sx, sy = compute_resized_shape(
            src_h=src_h,
            src_w=src_w,
            target_h=target_h,
            target_w=target_w,
            stretch=bool(args.stretch),
            fit_mode=str(args.fit_mode),
        )

        up = upsample_temperature(
            arr=src,
            out_h=out_h,
            out_w=out_w,
            method=args.method,
            sharpen_amount=float(args.sharpen_amount),
            sharpen_sigma=float(args.sharpen_sigma),
            guide_gray=guide_gray,
            guide_gain=float(args.guide_gain),
        )

        if args.preserve_range:
            up = np.clip(up, src_min, src_max)

        tmin_use = tmin_global
        tmax_use = tmax_global
        norm, tmin_use, tmax_use = normalize_temperature(up, tmin_use, tmax_use)
        turbo = colormap_turbo(norm)
        gray = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)

        stem = stem_from_temperature_npy(p)

        out_npy = out_dir / f"{stem}_temperature.npy"
        out_norm = out_dir / f"{stem}_temperature_norm.png"
        out_turbo = out_dir / f"{stem}_temperature_turbo.png"
        out_meta = out_dir / f"{stem}_temperature_meta.json"

        np.save(out_npy, up.astype(np.float32))
        ensure_parent(out_norm)
        cv2.imwrite(str(out_norm), gray)
        save_rgb(out_turbo, turbo)

        meta = {
            "source_npy": str(p),
            "output_npy": str(out_npy),
            "output_norm_png": str(out_norm),
            "output_turbo_png": str(out_turbo),
            "source_shape": [int(src_h), int(src_w)],
            "target_shape": [int(target_h), int(target_w)],
            "output_shape": [int(out_h), int(out_w)],
            "resize_scale_x": float(sx),
            "resize_scale_y": float(sy),
            "method": args.method,
            "sharpen_amount": float(args.sharpen_amount),
            "sharpen_sigma": float(args.sharpen_sigma),
            "guide_image": str(args.guide_image) if args.guide_image else None,
            "guide_gain": float(args.guide_gain),
            "preserve_range": bool(args.preserve_range),
            "source_min": src_min,
            "source_max": src_max,
            "tmin_used": float(tmin_use),
            "tmax_used": float(tmax_use),
        }
        ensure_parent(out_meta)
        out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        items.append(meta)
        resize_info[stem] = (int(src_h), int(src_w), int(out_h), int(out_w))
        print(
            f"[{i}/{len(files)}] {p.name} -> {out_npy.name} "
            f"{src_h}x{src_w} => {out_h}x{out_w} (sx={sx:.6f}, sy={sy:.6f})"
        )

    if args.poses_in and args.poses_out:
        rescale_pose_dir(Path(args.poses_in), Path(args.poses_out), resize_info)

    manifest_path = Path(args.manifest) if args.manifest else out_dir / "thermal_upsample_manifest.json"
    ensure_parent(manifest_path)
    manifest = {
        "input_dir": str(input_dir),
        "pattern": args.pattern,
        "count": len(items),
        "target_shape": [int(target_h), int(target_w)],
        "stretch": bool(args.stretch),
        "fit_mode": args.fit_mode,
        "method": args.method,
        "sharpen_amount": float(args.sharpen_amount),
        "sharpen_sigma": float(args.sharpen_sigma),
        "guide_image": str(args.guide_image) if args.guide_image else None,
        "guide_gain": float(args.guide_gain),
        "preserve_range": bool(args.preserve_range),
        "poses_in": (str(args.poses_in) if args.poses_in else None),
        "poses_out": (str(args.poses_out) if args.poses_out else None),
        "global_normalize": bool(args.global_normalize),
        "tmin_used": (float(tmin_global) if tmin_global is not None else None),
        "tmax_used": (float(tmax_global) if tmax_global is not None else None),
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
