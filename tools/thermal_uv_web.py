#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import copy
import json
import threading
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

from thermal_uv_tools import (
    MeshProjectionModel,
    MeshStickerPose,
    bake_mesh_projection_to_uv,
    count_saved_object_frames,
    default_mesh_sticker_pose,
    discover_dataset_objects,
    ensure_dataset_view_processed,
    finalize_dataset_object,
    get_dataset_view_rgb_paths,
    load_mesh_projection_model,
    load_optional_rgb_image,
    load_rgb_image,
    make_placeholder_rgb,
    orbit_camera_vectors,
    prepare_dataset_object_texture,
    render_mesh_preview,
    render_sticker_overlay,
    save_rgb_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thermal UV canvas web UI")
    parser.add_argument("--data-root", default="data/Data_Mar27")
    parser.add_argument("--session-root", default="runs/dataset_sessions")
    parser.add_argument("--models-root", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--object-filter", default=None)
    parser.add_argument("--start-object", default=None)
    parser.add_argument("--only-with-model", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--render-width", type=int, default=960)
    parser.add_argument("--render-height", type=int, default=640)
    parser.add_argument(
        "--render-backend",
        choices=["auto", "cpu", "pyrender"],
        default="auto",
        help="Preview renderer backend: auto tries pyrender/OpenGL first, then falls back to CPU",
    )
    parser.add_argument(
        "--bake-backend",
        choices=["auto", "cpu", "torch-cuda"],
        default="auto",
        help="UV bake backend used when saving a frame: auto prefers PyTorch CUDA on NVIDIA, then falls back to CPU",
    )
    parser.add_argument(
        "--bake-max-pairs",
        type=int,
        default=4000000,
        help="Maximum ray-triangle pairs per CUDA batch when using torch-cuda bake",
    )
    parser.add_argument("--ray-step", type=int, default=2)
    parser.add_argument("--max-rays", type=int, default=120000)
    parser.add_argument("--write-opacity", type=float, default=1.0)
    parser.add_argument("--default-texture-size", type=int, default=2048)
    parser.add_argument("--fill-kernel", type=int, default=25)
    parser.add_argument("--thermal-alpha", type=float, default=0.9)
    parser.add_argument("--use-uv1", action="store_true")
    parser.add_argument("--tmin", type=float, default=None)
    parser.add_argument("--tmax", type=float, default=None)
    return parser.parse_args()


def rgb_to_data_url(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def pose_to_payload(pose: MeshStickerPose) -> dict:
    return {
        "camera_yaw_deg": float(pose.camera_yaw_deg),
        "camera_pitch_deg": float(pose.camera_pitch_deg),
        "camera_radius": float(pose.camera_radius),
        "camera_fov_deg": float(pose.camera_fov_deg),
        "target_x": float(pose.target_x),
        "target_y": float(pose.target_y),
        "target_z": float(pose.target_z),
        "sticker_center_x": float(pose.sticker_center_x),
        "sticker_center_y": float(pose.sticker_center_y),
        "sticker_scale": float(pose.sticker_scale),
        "sticker_angle_deg": float(pose.sticker_angle_deg),
        "sticker_opacity": float(pose.sticker_opacity),
        "render_width": int(pose.render_width),
        "render_height": int(pose.render_height),
    }


def payload_to_pose(payload: dict, render_width: int, render_height: int) -> MeshStickerPose:
    return MeshStickerPose(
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
        render_width=int(render_width),
        render_height=int(render_height),
    )


class PyrenderMeshPreviewRenderer:
    def __init__(self, model: MeshProjectionModel, width: int, height: int):
        import pyrender
        import trimesh

        self._lock = threading.Lock()
        self._pyrender = pyrender
        self.viewport_width = int(width)
        self.viewport_height = int(height)

        uv = model.uv
        img = model.texture_rgb
        ih, iw = img.shape[:2]
        xs = np.clip(np.round(uv[:, 0] * (iw - 1)).astype(np.int32), 0, iw - 1)
        ys = np.clip(np.round((1.0 - uv[:, 1]) * (ih - 1)).astype(np.int32), 0, ih - 1)
        vertex_colors = img[ys, xs]

        mesh_tm = trimesh.Trimesh(
            vertices=model.vertices,
            faces=model.faces,
            vertex_colors=vertex_colors,
            process=False,
        )
        scene = pyrender.Scene(
            bg_color=[18.0 / 255.0, 18.0 / 255.0, 18.0 / 255.0, 1.0],
            ambient_light=[0.18, 0.18, 0.18],
        )
        scene.add(pyrender.Mesh.from_trimesh(mesh_tm, smooth=False))

        camera = pyrender.PerspectiveCamera(
            yfov=np.deg2rad(45.0),
            aspectRatio=float(self.viewport_width) / float(self.viewport_height),
        )
        self.camera = camera
        self.camera_node = scene.add(camera, pose=np.eye(4, dtype=np.float32))
        light = pyrender.DirectionalLight(color=np.ones(3, dtype=np.float32), intensity=3.0)
        self.light_node = scene.add(light, pose=np.eye(4, dtype=np.float32))
        self.scene = scene
        self.renderer = pyrender.OffscreenRenderer(
            viewport_width=self.viewport_width,
            viewport_height=self.viewport_height,
        )

    def render(self, pose: MeshStickerPose) -> np.ndarray:
        if int(pose.render_width) != self.viewport_width or int(pose.render_height) != self.viewport_height:
            raise ValueError("Pyrender preview renderer viewport does not match pose size")

        cam_pos, right, up, forward = orbit_camera_vectors(pose)
        cam_pose = np.eye(4, dtype=np.float32)
        cam_pose[:3, 0] = right
        cam_pose[:3, 1] = up
        cam_pose[:3, 2] = -forward
        cam_pose[:3, 3] = cam_pos

        with self._lock:
            self.camera.yfov = np.deg2rad(float(pose.camera_fov_deg))
            self.scene.set_pose(self.camera_node, cam_pose)
            self.scene.set_pose(self.light_node, cam_pose)
            color, _ = self.renderer.render(self.scene)
        if color.ndim == 3 and color.shape[2] > 3:
            return color[:, :, :3].copy()
        return color.copy()

    def close(self) -> None:
        with self._lock:
            if self.renderer is not None:
                self.renderer.delete()
                self.renderer = None


class DatasetCanvasService:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.data_root = Path(args.data_root)
        self.session_root = Path(args.session_root)
        self.session_root.mkdir(parents=True, exist_ok=True)
        self.models_root = Path(args.models_root) if args.models_root else None
        self.model_cache: dict[str, tuple[MeshProjectionModel, Path]] = {}
        self.preview_renderer_cache: dict[tuple[str, int, int], PyrenderMeshPreviewRenderer] = {}
        self.preview_renderer_failures: dict[tuple[str, int, int], str] = {}
        self.view_stems_cache: dict[str, list[str]] = {}
        self.view_rgb_paths_cache: dict[str, list[Path]] = {}
        self.frame_asset_cache: dict[tuple[str, str, int], dict] = {}
        self.image_data_url_cache: dict[str, tuple[int, str]] = {}
        self.refresh()

    def refresh(self) -> None:
        for renderer in self.preview_renderer_cache.values():
            try:
                renderer.close()
            except Exception:
                pass
        self.preview_renderer_cache.clear()
        self.preview_renderer_failures.clear()
        self.objects = discover_dataset_objects(
            data_root=self.data_root,
            session_root=self.session_root,
            models_root=self.models_root,
        )
        self.object_map = {obj.display_name: obj for obj in self.objects}
        self.view_stems_cache.clear()
        self.view_rgb_paths_cache.clear()
        self.frame_asset_cache.clear()
        self.image_data_url_cache.clear()

    def _view_cache_key(self, view) -> str:
        return str(view.capture_dir.resolve())

    def get_view_stems(self, view) -> list[str]:
        cache_key = self._view_cache_key(view)
        if cache_key not in self.view_stems_cache:
            self.view_stems_cache[cache_key] = ensure_dataset_view_processed(
                view, tmin=self.args.tmin, tmax=self.args.tmax
            )
        return self.view_stems_cache[cache_key]

    def get_view_rgb_paths(self, view) -> list[Path]:
        cache_key = self._view_cache_key(view)
        if cache_key not in self.view_rgb_paths_cache:
            self.view_rgb_paths_cache[cache_key] = get_dataset_view_rgb_paths(view)
        return self.view_rgb_paths_cache[cache_key]

    def get_frame_assets(self, view, stem: str, frame_idx: int) -> dict:
        cache_key = (self._view_cache_key(view), stem, int(frame_idx))
        if cache_key in self.frame_asset_cache:
            return self.frame_asset_cache[cache_key]

        source_rgb = load_rgb_image(view.processed_thermal_dir / f"{stem}_temperature_turbo.png")
        rgb_paths = self.get_view_rgb_paths(view)
        matched_rgb = None
        if frame_idx < len(rgb_paths):
            matched_rgb = load_optional_rgb_image(rgb_paths[frame_idx])
        if matched_rgb is None:
            matched_rgb = make_placeholder_rgb(
                self.args.render_width,
                self.args.render_height,
                "No RGB Match",
                ["This view has no aligned RGB frame for display."],
            )

        assets = {
            "source_rgb": source_rgb,
            "source_data_url": rgb_to_data_url(source_rgb),
            "matched_rgb_data_url": rgb_to_data_url(matched_rgb),
        }
        self.frame_asset_cache[cache_key] = assets
        if len(self.frame_asset_cache) > 12:
            oldest_key = next(iter(self.frame_asset_cache))
            self.frame_asset_cache.pop(oldest_key, None)
        return assets

    def get_image_data_url(self, path: Path) -> str:
        resolved = str(path.resolve())
        mtime_ns = path.stat().st_mtime_ns
        cached = self.image_data_url_cache.get(resolved)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]

        data_url = rgb_to_data_url(load_rgb_image(path))
        self.image_data_url_cache[resolved] = (mtime_ns, data_url)
        if len(self.image_data_url_cache) > 24:
            oldest_key = next(iter(self.image_data_url_cache))
            self.image_data_url_cache.pop(oldest_key, None)
        return data_url

    def list_objects(self) -> list[dict]:
        items = []
        for obj in self.objects:
            items.append(
                {
                    "id": obj.display_name,
                    "display_name": obj.display_name,
                    "collection": obj.collection,
                    "canonical_name": obj.canonical_name,
                    "has_model": obj.model_path is not None,
                    "saved_frames": count_saved_object_frames(obj),
                    "views": [
                        {"name": view.name, "role": view.role}
                        for view in obj.views
                    ],
                }
            )
        return items

    def get_object(self, object_id: str):
        if object_id not in self.object_map:
            raise ValueError(f"Unknown object id: {object_id}")
        return self.object_map[object_id]

    def get_model_bundle(self, obj) -> tuple[MeshProjectionModel, Path]:
        if obj.model_path is None:
            raise ValueError(f"Object has no model: {obj.display_name}")
        cache_key = str(obj.model_path.resolve())
        if cache_key not in self.model_cache:
            texture_path = prepare_dataset_object_texture(
                obj, default_texture_size=int(self.args.default_texture_size)
            )
            self.model_cache[cache_key] = (
                load_mesh_projection_model(obj.model_path, texture_path),
                texture_path,
            )
        return self.model_cache[cache_key]

    def render_mesh_view(self, obj, model: MeshProjectionModel, pose: MeshStickerPose) -> tuple[np.ndarray, dict]:
        requested = str(self.args.render_backend)
        preview_ms = 0.0
        fallback_reason = None
        key = None

        if requested in ("auto", "pyrender") and obj.model_path is not None:
            key = (
                str(obj.model_path.resolve()),
                int(pose.render_width),
                int(pose.render_height),
            )
            if key in self.preview_renderer_failures:
                fallback_reason = self.preview_renderer_failures[key]
            else:
                try:
                    renderer = self.preview_renderer_cache.get(key)
                    if renderer is None:
                        renderer = PyrenderMeshPreviewRenderer(
                            model=model,
                            width=int(pose.render_width),
                            height=int(pose.render_height),
                        )
                        self.preview_renderer_cache[key] = renderer
                    t0 = perf_counter()
                    image = renderer.render(pose)
                    preview_ms = (perf_counter() - t0) * 1000.0
                    return image, {
                        "requested": requested,
                        "active": "pyrender",
                        "preview_ms": preview_ms,
                        "fallback_reason": None,
                    }
                except Exception as exc:
                    fallback_reason = f"{type(exc).__name__}: {exc}"
                    self.preview_renderer_failures[key] = fallback_reason
                    renderer = self.preview_renderer_cache.pop(key, None)
                    if renderer is not None:
                        try:
                            renderer.close()
                        except Exception:
                            pass
                    if requested == "pyrender":
                        raise RuntimeError(f"Pyrender preview backend failed: {fallback_reason}") from exc

        t0 = perf_counter()
        image = render_mesh_preview(model, pose)
        preview_ms = (perf_counter() - t0) * 1000.0
        return image, {
            "requested": requested,
            "active": "cpu",
            "preview_ms": preview_ms,
            "fallback_reason": fallback_reason,
        }

    def build_context(
        self,
        object_id: str,
        view_idx: int,
        frame_idx: int,
        pose_payload: dict | None,
    ) -> dict:
        obj = self.get_object(object_id)
        if not obj.views:
            raise ValueError(f"Object has no views: {obj.display_name}")
        view_idx = max(0, min(int(view_idx), len(obj.views) - 1))
        view = obj.views[view_idx]

        stems = self.get_view_stems(view)
        if not stems:
            raise ValueError(f"No thermal frames found in {view.thermal_dir}")
        frame_idx = max(0, min(int(frame_idx), len(stems) - 1))
        stem = stems[frame_idx]
        frame_assets = self.get_frame_assets(view, stem, frame_idx)
        source_rgb = frame_assets["source_rgb"]

        pose_json = view.poses_dir / f"{stem}_pose.json"
        out_projected = view.project_dir / f"{stem}_mesh_projected.png"
        out_overlay = view.project_dir / f"{stem}_mesh_overlay.png"

        model_ready = obj.model_path is not None
        model = None
        texture_path = None
        mesh_view = make_placeholder_rgb(
            self.args.render_width,
            self.args.render_height,
            "Model Preview Unavailable",
            ["No GLB found for this object yet."],
        )
        overlay_view = make_placeholder_rgb(
            self.args.render_width,
            self.args.render_height,
            "Sticker Overlay Unavailable",
            ["Add a model first, then this panel becomes interactive."],
        )
        uv_preview = make_placeholder_rgb(
            self.args.render_width,
            self.args.render_height,
            "UV Preview Unavailable",
            ["No saved projection for this frame yet."],
        )
        uv_preview_data_url = rgb_to_data_url(uv_preview)
        render_info = {
            "requested": str(self.args.render_backend),
            "active": None,
            "preview_ms": None,
            "fallback_reason": None,
        }

        if model_ready:
            try:
                model, texture_path = self.get_model_bundle(obj)
            except Exception as exc:
                model_ready = False
                mesh_view = make_placeholder_rgb(
                    self.args.render_width,
                    self.args.render_height,
                    "Model Preview Failed",
                    [str(exc)],
                )
                overlay_view = make_placeholder_rgb(
                    self.args.render_width,
                    self.args.render_height,
                    "Sticker Overlay Failed",
                    ["Fix model or UV first, then reload the page."],
                )

        if model_ready and model is not None:
            if pose_payload is not None:
                pose = payload_to_pose(
                    pose_payload,
                    render_width=int(self.args.render_width),
                    render_height=int(self.args.render_height),
                )
            elif pose_json.exists():
                pose = MeshStickerPose.load(pose_json)
            else:
                pose = default_mesh_sticker_pose(
                    model=model,
                    source_shape=source_rgb.shape[:2],
                    render_w=int(self.args.render_width),
                    render_h=int(self.args.render_height),
                )
            pose.render_width = int(self.args.render_width)
            pose.render_height = int(self.args.render_height)
            mesh_view, render_info = self.render_mesh_view(obj, model, pose)
            _, overlay_view, _ = render_sticker_overlay(
                source_rgb, mesh_view, pose.as_sticker()
            )
            if out_overlay.exists():
                uv_preview_data_url = self.get_image_data_url(out_overlay)
            elif texture_path is not None and texture_path.exists():
                uv_preview_data_url = self.get_image_data_url(texture_path)
        else:
            pose = None

        return {
            "object": {
                "id": obj.display_name,
                "display_name": obj.display_name,
                "collection": obj.collection,
                "canonical_name": obj.canonical_name,
                "has_model": obj.model_path is not None,
                "saved_frames": count_saved_object_frames(obj),
            },
            "view": {
                "index": view_idx,
                "name": view.name,
                "role": view.role,
            },
            "frame": {
                "index": frame_idx,
                "stem": stem,
                "count": len(stems),
                "stems": stems,
            },
            "model_ready": model_ready,
            "pose": (pose_to_payload(pose) if pose is not None else None),
            "paths": {
                "pose_json": str(pose_json),
                "project_dir": str(view.project_dir),
                "final_dir": str(obj.session_dir / "final"),
                "output_overlay": str(out_overlay),
            },
            "images": {
                "mesh": rgb_to_data_url(mesh_view),
                "overlay": rgb_to_data_url(overlay_view),
                "source": frame_assets["source_data_url"],
                "matched_rgb": frame_assets["matched_rgb_data_url"],
                "uv_preview": uv_preview_data_url,
            },
            "render": render_info,
        }

    def save_frame(
        self,
        object_id: str,
        view_idx: int,
        frame_idx: int,
        pose_payload: dict,
    ) -> dict:
        obj = self.get_object(object_id)
        view = obj.views[max(0, min(int(view_idx), len(obj.views) - 1))]
        stems = self.get_view_stems(view)
        frame_idx = max(0, min(int(frame_idx), len(stems) - 1))
        stem = stems[frame_idx]
        if obj.model_path is None:
            raise ValueError(f"Object has no model: {obj.display_name}")

        model, _ = self.get_model_bundle(obj)
        source_rgb = load_rgb_image(view.processed_thermal_dir / f"{stem}_temperature_turbo.png")
        source_temp = np.load(view.processed_thermal_dir / f"{stem}_temperature.npy").astype(np.float32)

        pose = payload_to_pose(
            pose_payload,
            render_width=int(self.args.render_width),
            render_height=int(self.args.render_height),
        )
        pose_json = view.poses_dir / f"{stem}_pose.json"
        out_projected = view.project_dir / f"{stem}_mesh_projected.png"
        out_overlay = view.project_dir / f"{stem}_mesh_overlay.png"
        out_temp_npy = view.project_dir / f"{stem}_mesh_temperature.npy"
        out_temp_img = view.project_dir / f"{stem}_mesh_temperature_turbo.png"

        pose_json.parent.mkdir(parents=True, exist_ok=True)
        view.project_dir.mkdir(parents=True, exist_ok=True)
        baked = bake_mesh_projection_to_uv(
            model=model,
            pose=pose,
            source_rgb=source_rgb,
            source_temp=source_temp,
            bake_backend=str(self.args.bake_backend),
            bake_max_pairs=int(self.args.bake_max_pairs),
            ray_step=int(self.args.ray_step),
            max_rays=(None if self.args.max_rays <= 0 else int(self.args.max_rays)),
            write_opacity=float(self.args.write_opacity),
            tmin=self.args.tmin,
            tmax=self.args.tmax,
        )
        pose.save(pose_json)
        save_rgb_image(out_projected, baked["projected_rgb"])
        save_rgb_image(out_overlay, baked["overlay_rgb"])
        np.save(out_temp_npy, baked["temperature_map"].astype(np.float32))
        save_rgb_image(out_temp_img, baked["temperature_turbo"])
        return {
            "message": (
                f"Saved {obj.display_name} / {view.name} / {stem} "
                f"(coverage={baked['coverage_ratio']:.5f}, "
                f"bake={str(baked['stats'].get('bake_backend', 'cpu')).upper()}, "
                f"intersection={float(baked['stats'].get('intersection_ms', 0.0)):.1f} ms, "
                f"total={float(baked['stats'].get('total_bake_ms', 0.0)):.1f} ms)"
            ),
            "coverage_ratio": baked["coverage_ratio"],
            "saved_frames": count_saved_object_frames(obj),
            "bake_backend": baked["stats"].get("bake_backend", "cpu"),
            "intersection_ms": baked["stats"].get("intersection_ms"),
            "total_bake_ms": baked["stats"].get("total_bake_ms"),
        }

    def finalize_object(self, object_id: str) -> dict:
        obj = self.get_object(object_id)
        if obj.model_path is None:
            raise ValueError(f"Object has no model: {obj.display_name}")
        return finalize_dataset_object(
            obj=obj,
            fill_kernel=int(self.args.fill_kernel),
            thermal_alpha=float(self.args.thermal_alpha),
            tmin=self.args.tmin,
            tmax=self.args.tmax,
            use_uv1=bool(self.args.use_uv1),
        )


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Thermal UV Studio</title>
  <style>
    :root {
      --ink: #10212b;
      --muted: #56727a;
      --bg: #edf4f6;
      --card: rgba(255, 255, 255, 0.92);
      --card-strong: rgba(255, 255, 255, 0.96);
      --line: rgba(16, 33, 43, 0.10);
      --brand: #0f766e;
      --brand-deep: #0f3d4c;
      --accent: #f59e0b;
      --focus: rgba(15, 118, 110, 0.20);
      --shadow: 0 20px 40px rgba(16, 33, 43, 0.12);
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; font-family: "Avenir Next", "Segoe UI Variable", "IBM Plex Sans", "Helvetica Neue", sans-serif; color: var(--ink); }
    body {
      background:
        radial-gradient(circle at top left, rgba(15, 118, 110, 0.10), transparent 22%),
        radial-gradient(circle at top right, rgba(245, 158, 11, 0.12), transparent 26%),
        linear-gradient(180deg, #f5fafb 0%, #eaf1f4 100%);
    }
    .app {
      display: grid;
      grid-template-columns: 340px minmax(0, 1fr);
      min-height: 100vh;
      gap: 18px;
      padding: 18px;
    }
    .sidebar, .main {
      min-width: 0;
    }
    .sidebar {
      background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(245,250,252,0.92));
      border: 1px solid var(--line);
      border-radius: 26px;
      box-shadow: var(--shadow);
      padding: 18px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      position: sticky;
      top: 18px;
      height: calc(100vh - 36px);
      overflow: auto;
    }
    .hero {
      padding: 18px 18px 16px;
      border-radius: 22px;
      color: white;
      background: linear-gradient(140deg, var(--brand-deep) 0%, var(--brand) 58%, var(--accent) 140%);
    }
    .hero h1 { margin: 0 0 6px 0; font-size: 1.7rem; line-height: 1.05; }
    .hero p { margin: 0; opacity: 0.92; font-size: 0.95rem; }
    .field label {
      display: block;
      font-weight: 600;
      font-size: 0.84rem;
      margin-bottom: 6px;
    }
    .field input, .field select, .field button, .toolbar button {
      width: 100%;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: var(--card-strong);
      padding: 10px 12px;
      font-size: 0.95rem;
      color: var(--ink);
      transition: border-color 120ms ease, transform 120ms ease, box-shadow 120ms ease, background 120ms ease;
    }
    .field input:focus-visible, .field select:focus-visible, .field button:focus-visible, .toolbar button:focus-visible, .view-buttons button:focus-visible {
      outline: none;
      border-color: rgba(15,118,110,0.40);
      box-shadow: 0 0 0 4px var(--focus);
    }
    .field input[type="checkbox"] {
      width: auto;
      margin-right: 8px;
      transform: scale(1.1);
    }
    .field select[size] {
      min-height: 280px;
      padding: 6px;
    }
    .inline { display: flex; gap: 10px; }
    .inline > * { flex: 1; }
    .toolbar {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    .toolbar button {
      width: auto;
      cursor: pointer;
      background: var(--card-strong);
    }
    .field button:hover, .toolbar button:hover, .view-buttons button:hover {
      transform: translateY(-1px);
      border-color: rgba(15,118,110,0.20);
      box-shadow: 0 10px 22px rgba(16, 33, 43, 0.10);
    }
    .toolbar button.primary {
      background: linear-gradient(180deg, #157d74 0%, #0f766e 100%);
      color: white;
      border-color: rgba(15,118,110,0.45);
    }
    .toolbar button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }
    .status {
      padding: 12px 14px;
      border-radius: 16px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.90);
      backdrop-filter: blur(10px);
      font-size: 0.92rem;
      line-height: 1.4;
    }
    .status.success { border-color: rgba(21,128,61,0.22); background: rgba(240,253,244,0.96); }
    .status.error { border-color: rgba(220,38,38,0.22); background: rgba(254,242,242,0.96); }
    .metric-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .metric {
      background: rgba(255,255,255,0.84);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 12px;
    }
    .metric .label { display: block; font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }
    .metric .value { display: block; font-size: 1.28rem; font-weight: 700; margin-top: 4px; }
    .main {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .summary {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      padding: 14px 16px;
      border-radius: 20px;
      border: 1px solid var(--line);
      background: linear-gradient(180deg, rgba(255,255,255,0.94), rgba(246,251,252,0.88));
      box-shadow: var(--shadow);
      font-size: 0.92rem;
    }
    .chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border-radius: 999px;
      padding: 8px 12px;
      background: rgba(15, 118, 110, 0.08);
      color: var(--brand-deep);
      font-weight: 600;
    }
    .panel-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    .panel-grid.bottom {
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }
    .card {
      min-width: 0;
      border-radius: 24px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.90);
      box-shadow: var(--shadow);
      overflow: hidden;
    }
    .card header {
      padding: 12px 16px;
      border-bottom: 1px solid var(--line);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: linear-gradient(180deg, rgba(255,255,255,0.98), rgba(243,248,250,0.94));
    }
    .card header h2 {
      margin: 0;
      font-size: 1rem;
    }
    .hint {
      color: var(--muted);
      font-size: 0.84rem;
    }
    canvas {
      width: 100%;
      display: block;
      background:
        radial-gradient(circle at top left, rgba(15, 118, 110, 0.05), transparent 24%),
        linear-gradient(180deg, #eef3f7, #e8eef2);
      cursor: crosshair;
    }
    .controls {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    .control-card {
      border-radius: 22px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.92);
      box-shadow: var(--shadow);
      padding: 16px;
    }
    .control-card h3 { margin: 0 0 12px 0; font-size: 1rem; }
    .slider-row { margin-bottom: 12px; }
    .slider-row label {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      font-size: 0.88rem;
      margin-bottom: 6px;
    }
    .slider-row input[type="range"] {
      width: 100%;
      accent-color: var(--brand);
    }
    .view-buttons {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .view-buttons button {
      flex: 1 1 auto;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.96);
      padding: 10px 12px;
      cursor: pointer;
    }
    .view-buttons button.active {
      background: linear-gradient(180deg, #157d74 0%, #0f766e 100%);
      color: white;
      border-color: rgba(15,118,110,0.45);
    }
    .path-box {
      padding: 12px 14px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.88);
      white-space: pre-wrap;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.8rem;
      line-height: 1.45;
    }
    @media (max-width: 1280px) {
      .app { grid-template-columns: 1fr; }
      .sidebar { position: relative; top: 0; height: auto; }
      .panel-grid, .panel-grid.bottom, .controls { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="hero">
        <h1>Thermal UV Studio</h1>
        <p>Canvas-based local UI with mouse + keyboard controls for thermal-to-UV alignment.</p>
      </div>

      <div class="field">
        <label for="collectionFilter">Collection</label>
        <select id="collectionFilter"></select>
      </div>
      <div class="field">
        <label for="searchInput">Object Filter</label>
        <input id="searchInput" type="text" placeholder="Search object name">
      </div>
      <div class="field">
        <label><input id="onlyModelCheckbox" type="checkbox"> Only With Model</label>
      </div>
      <div class="inline">
        <div class="field">
          <label>&nbsp;</label>
          <button id="prevObjectBtn">Prev Object</button>
        </div>
        <div class="field">
          <label>&nbsp;</label>
          <button id="nextObjectBtn">Next Object</button>
        </div>
      </div>
      <div class="field">
        <label for="objectSelect">Objects</label>
        <select id="objectSelect" size="16"></select>
      </div>
      <div class="field">
        <label>Views</label>
        <div id="viewButtons" class="view-buttons"></div>
      </div>
      <div class="inline">
        <div class="field">
          <label>&nbsp;</label>
          <button id="prevFrameBtn">Prev Frame</button>
        </div>
        <div class="field">
          <label>&nbsp;</label>
          <button id="nextFrameBtn">Next Frame</button>
        </div>
      </div>
      <div class="metric-grid">
        <div class="metric"><span class="label">Filtered Objects</span><span id="metricObjects" class="value">-</span></div>
        <div class="metric"><span class="label">Views</span><span id="metricViews" class="value">-</span></div>
        <div class="metric"><span class="label">Frames</span><span id="metricFrames" class="value">-</span></div>
        <div class="metric"><span class="label">Saved Frames</span><span id="metricSaved" class="value">-</span></div>
        <div class="metric"><span class="label">Preview Backend</span><span id="metricBackend" class="value">-</span></div>
        <div class="metric"><span class="label">Preview Time</span><span id="metricPreviewMs" class="value">-</span></div>
      </div>
      <div id="statusBox" class="status">Loading dataset...</div>
      <div class="status">
        <strong>Mouse</strong><br>
        Mesh canvas: drag orbit camera, wheel zoom, shift+wheel FOV.<br>
        Overlay canvas: drag move sticker, right-drag rotate, wheel scale, shift+wheel opacity.
      </div>
      <div class="status">
        <strong>Keyboard</strong><br>
        Camera: i/m, j/l, u/o, [ ]<br>
        Sticker: w/a/s/d, q/e, z/x, c/v<br>
        Workflow: Enter save, Shift+Enter save+next, t lock, n/p object, b view, ,/. frame, r reset, f finalize
      </div>
    </aside>

    <main class="main">
      <div class="summary" id="summaryBar"></div>

      <div class="toolbar">
        <button id="saveBtn" class="primary">Save Current Frame</button>
        <button id="saveNextBtn">Save + Next</button>
        <button id="resetBtn">Reset Pose</button>
        <button id="finalizeBtn">Finalize Object</button>
        <button id="rescanBtn">Rescan Dataset</button>
      </div>

      <section class="panel-grid">
        <article class="card">
          <header>
            <h2>Mesh Preview</h2>
            <span class="hint">Mouse drag to orbit camera</span>
          </header>
          <canvas id="meshCanvas" width="960" height="640" tabindex="0"></canvas>
        </article>
        <article class="card">
          <header>
            <h2>Thermal Sticker Overlay</h2>
            <span class="hint">Mouse drag to move sticker</span>
          </header>
          <canvas id="overlayCanvas" width="960" height="640" tabindex="0"></canvas>
        </article>
      </section>

      <section class="panel-grid bottom">
        <article class="card">
          <header><h2>Thermal Frame</h2><span id="thermalCaption" class="hint"></span></header>
          <canvas id="sourceCanvas" width="640" height="420"></canvas>
        </article>
        <article class="card">
          <header><h2>Matched RGB</h2><span class="hint">Sorted frame index match</span></header>
          <canvas id="rgbCanvas" width="640" height="420"></canvas>
        </article>
        <article class="card">
          <header><h2>UV Preview / Last Saved</h2><span class="hint">Saved overlay or base texture</span></header>
          <canvas id="uvCanvas" width="640" height="420"></canvas>
        </article>
      </section>

      <section class="controls">
        <article class="control-card">
          <h3>Camera Controls</h3>
          <div class="slider-row">
            <label for="yawSlider"><span>Yaw</span><strong id="yawValue">0</strong></label>
            <input id="yawSlider" type="range" min="-180" max="180" step="0.2">
          </div>
          <div class="slider-row">
            <label for="pitchSlider"><span>Pitch</span><strong id="pitchValue">0</strong></label>
            <input id="pitchSlider" type="range" min="-85" max="85" step="0.2">
          </div>
          <div class="slider-row">
            <label for="radiusSlider"><span>Radius</span><strong id="radiusValue">0</strong></label>
            <input id="radiusSlider" type="range" min="0.05" max="20" step="0.01">
          </div>
          <div class="slider-row">
            <label for="fovSlider"><span>FOV</span><strong id="fovValue">0</strong></label>
            <input id="fovSlider" type="range" min="15" max="100" step="0.2">
          </div>
        </article>

        <article class="control-card">
          <h3>Sticker Controls</h3>
          <div class="field">
            <label><input id="stickerLockCheckbox" type="checkbox"> Lock sticker</label>
          </div>
          <div class="slider-row">
            <label for="centerXSlider"><span>Center X</span><strong id="centerXValue">0</strong></label>
            <input id="centerXSlider" type="range" min="0" max="960" step="1">
          </div>
          <div class="slider-row">
            <label for="centerYSlider"><span>Center Y</span><strong id="centerYValue">0</strong></label>
            <input id="centerYSlider" type="range" min="0" max="640" step="1">
          </div>
          <div class="slider-row">
            <label for="scaleSlider"><span>Scale</span><strong id="scaleValue">0</strong></label>
            <input id="scaleSlider" type="range" min="0.01" max="4" step="0.005">
          </div>
          <div class="slider-row">
            <label for="angleSlider"><span>Angle</span><strong id="angleValue">0</strong></label>
            <input id="angleSlider" type="range" min="-180" max="180" step="0.2">
          </div>
          <div class="slider-row">
            <label for="opacitySlider"><span>Opacity</span><strong id="opacityValue">0</strong></label>
            <input id="opacitySlider" type="range" min="0" max="1" step="0.01">
          </div>
        </article>
      </section>

      <div class="path-box" id="pathsBox">Loading paths...</div>
    </main>
  </div>

  <script>
    const appState = {
      bootstrap: null,
      filteredObjects: [],
      currentObjectId: null,
      currentViewIdx: 0,
      currentFrameIdx: 0,
      frameStems: [],
      pose: null,
      poseCache: {},
      stickerLocked: false,
      renderTimer: null,
      renderInFlight: false,
      renderPending: false,
      pendingResetPose: false,
      renderVersion: 0,
      lastFrameAssetKey: null,
      lastUvPreviewUrl: null,
      statusType: "info",
      dragging: null,
    };

    const meshCanvas = document.getElementById("meshCanvas");
    const overlayCanvas = document.getElementById("overlayCanvas");
    const sourceCanvas = document.getElementById("sourceCanvas");
    const rgbCanvas = document.getElementById("rgbCanvas");
    const uvCanvas = document.getElementById("uvCanvas");
    const statusBox = document.getElementById("statusBox");
    const summaryBar = document.getElementById("summaryBar");
    const objectSelect = document.getElementById("objectSelect");
    const collectionFilter = document.getElementById("collectionFilter");
    const searchInput = document.getElementById("searchInput");
    const onlyModelCheckbox = document.getElementById("onlyModelCheckbox");
    const viewButtons = document.getElementById("viewButtons");
    const pathsBox = document.getElementById("pathsBox");
    const thermalCaption = document.getElementById("thermalCaption");

    const controls = {
      yaw: document.getElementById("yawSlider"),
      pitch: document.getElementById("pitchSlider"),
      radius: document.getElementById("radiusSlider"),
      fov: document.getElementById("fovSlider"),
      centerX: document.getElementById("centerXSlider"),
      centerY: document.getElementById("centerYSlider"),
      scale: document.getElementById("scaleSlider"),
      angle: document.getElementById("angleSlider"),
      opacity: document.getElementById("opacitySlider"),
    };

    const valueEls = {
      yaw: document.getElementById("yawValue"),
      pitch: document.getElementById("pitchValue"),
      radius: document.getElementById("radiusValue"),
      fov: document.getElementById("fovValue"),
      centerX: document.getElementById("centerXValue"),
      centerY: document.getElementById("centerYValue"),
      scale: document.getElementById("scaleValue"),
      angle: document.getElementById("angleValue"),
      opacity: document.getElementById("opacityValue"),
    };

    function status(message, kind = "info") {
      appState.statusType = kind;
      statusBox.textContent = message;
      statusBox.className = `status ${kind}`;
    }

    function currentObject() {
      return appState.filteredObjects.find((item) => item.id === appState.currentObjectId) || null;
    }

    function currentViewKey() {
      return `${appState.currentObjectId}::${appState.currentViewIdx}`;
    }

    function isTextEntryTarget(target) {
      const el = target instanceof HTMLElement ? target : null;
      if (!el) return false;
      if (el.isContentEditable) return true;
      const tag = el.tagName ? el.tagName.toLowerCase() : "";
      if (tag === "textarea") return true;
      if (tag !== "input") return false;
      const type = (el.getAttribute("type") || "text").toLowerCase();
      return ["text", "search", "email", "url", "tel", "password", "number"].includes(type);
    }

    function hotkeyName(event) {
      const codeMap = {
        KeyI: "i",
        KeyM: "m",
        KeyJ: "j",
        KeyL: "l",
        KeyU: "u",
        KeyO: "o",
        KeyW: "w",
        KeyA: "a",
        KeyS: "s",
        KeyD: "d",
        KeyQ: "q",
        KeyE: "e",
        KeyZ: "z",
        KeyX: "x",
        KeyC: "c",
        KeyV: "v",
        KeyT: "t",
        KeyB: "b",
        KeyN: "n",
        KeyP: "p",
        KeyR: "r",
        KeyF: "f",
        BracketLeft: "[",
        BracketRight: "]",
        Comma: ",",
        Period: ".",
        Enter: "Enter",
      };
      return codeMap[event.code] || event.key;
    }

    function clonePose(pose) {
      return JSON.parse(JSON.stringify(pose));
    }

    function savePoseCache() {
      if (appState.pose) {
        appState.poseCache[currentViewKey()] = clonePose(appState.pose);
      }
    }

    function loadPoseCache() {
      const cached = appState.poseCache[currentViewKey()];
      return cached ? clonePose(cached) : null;
    }

    function drawImageOnCanvas(canvas, dataUrl) {
      const ctx = canvas.getContext("2d");
      const img = new Image();
      img.onload = () => {
        canvas.width = img.width;
        canvas.height = img.height;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0);
      };
      img.src = dataUrl;
    }

    function poseFieldMap() {
      return {
        yaw: "camera_yaw_deg",
        pitch: "camera_pitch_deg",
        radius: "camera_radius",
        fov: "camera_fov_deg",
        centerX: "sticker_center_x",
        centerY: "sticker_center_y",
        scale: "sticker_scale",
        angle: "sticker_angle_deg",
        opacity: "sticker_opacity",
      };
    }

    function syncControlsFromPose() {
      if (!appState.pose) return;
      const map = poseFieldMap();
      for (const [key, field] of Object.entries(map)) {
        controls[key].value = appState.pose[field];
        valueEls[key].textContent = Number(appState.pose[field]).toFixed(key === "centerX" || key === "centerY" ? 0 : 2);
      }
      document.getElementById("stickerLockCheckbox").checked = !!appState.stickerLocked;
      const lock = !!appState.stickerLocked;
      ["centerX", "centerY", "scale", "angle", "opacity"].forEach((key) => {
        controls[key].disabled = lock;
      });
    }

    function updatePoseFromControls() {
      if (!appState.pose) return;
      const map = poseFieldMap();
      for (const [key, field] of Object.entries(map)) {
        appState.pose[field] = Number(controls[key].value);
        valueEls[key].textContent = Number(appState.pose[field]).toFixed(key === "centerX" || key === "centerY" ? 0 : 2);
      }
    }

    function updateSummary(data) {
      const obj = data.object;
      const frame = data.frame;
      summaryBar.innerHTML = `
        <span class="chip">Object: ${obj.display_name}</span>
        <span class="chip">View: ${data.view.role} / ${data.view.name}</span>
        <span class="chip">Frame: ${frame.stem} (${frame.index + 1}/${frame.count})</span>
        <span class="chip">Model: ${data.model_ready ? "Ready" : "Missing"}</span>
        <span class="chip">Preview: ${(data.render.active || "none").toUpperCase()}${data.render.preview_ms != null ? ` · ${data.render.preview_ms.toFixed(1)} ms` : ""}</span>
      `;
      document.getElementById("metricObjects").textContent = String(appState.filteredObjects.length);
      document.getElementById("metricViews").textContent = String(currentObject().views.length);
      document.getElementById("metricFrames").textContent = String(frame.count);
      document.getElementById("metricSaved").textContent = String(obj.saved_frames);
      document.getElementById("metricBackend").textContent = (data.render.active || "-").toUpperCase();
      document.getElementById("metricPreviewMs").textContent = data.render.preview_ms != null ? `${data.render.preview_ms.toFixed(1)} ms` : "-";
      thermalCaption.textContent = `${frame.stem} (${frame.index + 1}/${frame.count})`;
      pathsBox.textContent = JSON.stringify(data.paths, null, 2);
    }

    function updateViewButtons() {
      const obj = currentObject();
      viewButtons.innerHTML = "";
      obj.views.forEach((view, idx) => {
        const btn = document.createElement("button");
        btn.textContent = `${view.role.toUpperCase()} · ${view.name}`;
        if (idx === appState.currentViewIdx) btn.classList.add("active");
        btn.addEventListener("click", () => {
          if (idx === appState.currentViewIdx) return;
          savePoseCache();
          appState.currentViewIdx = idx;
          appState.currentFrameIdx = 0;
          appState.pose = loadPoseCache();
          queueRender(appState.pose == null);
        });
        viewButtons.appendChild(btn);
      });
    }

    function populateObjectSelect() {
      objectSelect.innerHTML = "";
      appState.filteredObjects.forEach((obj) => {
        const opt = document.createElement("option");
        opt.value = obj.id;
        opt.textContent = `${obj.display_name} | views=${obj.views.length} | saved=${obj.saved_frames} | ${obj.has_model ? "MODEL" : "NO MODEL"}`;
        if (obj.id === appState.currentObjectId) opt.selected = true;
        objectSelect.appendChild(opt);
      });
    }

    function applyFilters() {
      const collection = collectionFilter.value;
      const needle = searchInput.value.trim().toLowerCase();
      const onlyModel = onlyModelCheckbox.checked;
      appState.filteredObjects = appState.bootstrap.objects.filter((obj) => {
        if (collection !== "All" && obj.collection !== collection) return false;
        if (needle && !obj.display_name.toLowerCase().includes(needle) && !obj.canonical_name.toLowerCase().includes(needle)) return false;
        if (onlyModel && !obj.has_model) return false;
        return true;
      });
      if (!appState.filteredObjects.length) {
        objectSelect.innerHTML = "";
        status("No objects match the current filters.", "error");
        return;
      }
      if (!appState.filteredObjects.some((obj) => obj.id === appState.currentObjectId)) {
        appState.currentObjectId = appState.filteredObjects[0].id;
        appState.currentViewIdx = 0;
        appState.currentFrameIdx = 0;
        appState.pose = null;
      }
      populateObjectSelect();
      updateViewButtons();
    }

    async function fetchJson(url, payload) {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Request failed");
      }
      return data;
    }

    async function requestRender(resetPose = false) {
      if (!appState.currentObjectId) return;
      const version = ++appState.renderVersion;
      const payload = {
        object_id: appState.currentObjectId,
        view_idx: appState.currentViewIdx,
        frame_idx: appState.currentFrameIdx,
        pose: resetPose ? null : appState.pose,
      };
      try {
        status("Rendering preview...", "info");
        const data = await fetchJson("/api/render", payload);
        if (version !== appState.renderVersion) return;
        appState.frameStems = data.frame.stems;
        appState.currentFrameIdx = data.frame.index;
        appState.pose = data.pose;
        if (appState.pose) {
          appState.poseCache[currentViewKey()] = clonePose(appState.pose);
        }
        const frameAssetKey = `${data.object.id}::${data.view.index}::${data.frame.stem}`;
        drawImageOnCanvas(meshCanvas, data.images.mesh);
        drawImageOnCanvas(overlayCanvas, data.images.overlay);
        if (frameAssetKey !== appState.lastFrameAssetKey) {
          drawImageOnCanvas(sourceCanvas, data.images.source);
          drawImageOnCanvas(rgbCanvas, data.images.matched_rgb);
          appState.lastFrameAssetKey = frameAssetKey;
        }
        if (data.images.uv_preview !== appState.lastUvPreviewUrl) {
          drawImageOnCanvas(uvCanvas, data.images.uv_preview);
          appState.lastUvPreviewUrl = data.images.uv_preview;
        }
        syncControlsFromPose();
        updateSummary(data);
        document.getElementById("saveBtn").disabled = !data.model_ready;
        document.getElementById("saveNextBtn").disabled = !data.model_ready;
        document.getElementById("resetBtn").disabled = !data.model_ready;
        document.getElementById("finalizeBtn").disabled = !data.object.has_model;
        const backend = (data.render.active || "none").toUpperCase();
        const previewMs = data.render.preview_ms != null ? `${data.render.preview_ms.toFixed(1)} ms` : "? ms";
        const fallback = data.render.fallback_reason ? ` CPU fallback after ${data.render.fallback_reason}.` : "";
        status(`Preview ready via ${backend} (${previewMs}). Mouse and keyboard are both active.${fallback}`, "success");
      } catch (err) {
        status(err.message, "error");
      }
    }

    function queueRender(resetPose = false) {
      if (!appState.currentObjectId) return;
      appState.renderPending = true;
      appState.pendingResetPose = appState.pendingResetPose || resetPose;
      if (appState.renderInFlight) return;

      const drainQueue = async () => {
        while (appState.renderPending && appState.currentObjectId) {
          const nextResetPose = appState.pendingResetPose;
          appState.renderPending = false;
          appState.pendingResetPose = false;
          appState.renderInFlight = true;
          try {
            await requestRender(nextResetPose);
          } finally {
            appState.renderInFlight = false;
          }
        }
      };
      drainQueue();
    }

    function scheduleRender(resetPose = false) {
      if (!appState.currentObjectId) return;
      clearTimeout(appState.renderTimer);
      appState.renderTimer = setTimeout(() => queueRender(resetPose), 75);
    }

    async function saveFrame(advanceNext) {
      if (!appState.pose) {
        status("Current object does not have a usable model or frame.", "error");
        return;
      }
      updatePoseFromControls();
      try {
        const data = await fetchJson("/api/save", {
          object_id: appState.currentObjectId,
          view_idx: appState.currentViewIdx,
          frame_idx: appState.currentFrameIdx,
          pose: appState.pose,
        });
        status(data.message, "success");
        const obj = currentObject();
        if (obj) obj.saved_frames = data.saved_frames;
        populateObjectSelect();
        if (advanceNext && appState.currentFrameIdx < appState.frameStems.length - 1) {
          appState.currentFrameIdx += 1;
        }
        queueRender(false);
      } catch (err) {
        status(err.message, "error");
      }
    }

    async function finalizeObject() {
      try {
        const data = await fetchJson("/api/finalize", {
          object_id: appState.currentObjectId,
        });
        status(`Finalized GLB: ${data.output_glb}`, "success");
        const obj = currentObject();
        if (obj) obj.saved_frames = data.frame_count;
        populateObjectSelect();
      } catch (err) {
        status(err.message, "error");
      }
    }

    function moveObject(step) {
      if (!appState.filteredObjects.length) return;
      savePoseCache();
      const idx = appState.filteredObjects.findIndex((obj) => obj.id === appState.currentObjectId);
      const nextIdx = Math.max(0, Math.min(appState.filteredObjects.length - 1, idx + step));
      appState.currentObjectId = appState.filteredObjects[nextIdx].id;
      appState.currentViewIdx = 0;
      appState.currentFrameIdx = 0;
      appState.pose = loadPoseCache();
      queueRender(appState.pose == null);
    }

    function moveFrame(step) {
      if (!appState.frameStems.length) return;
      savePoseCache();
      appState.currentFrameIdx = Math.max(0, Math.min(appState.frameStems.length - 1, appState.currentFrameIdx + step));
      appState.pose = loadPoseCache();
      queueRender(appState.pose == null);
    }

    function updatePose(updater) {
      if (!appState.pose) return;
      updater(appState.pose);
      syncControlsFromPose();
      scheduleRender();
    }

    function installCanvasInteractions() {
      const contextMenuBlock = (event) => event.preventDefault();
      meshCanvas.addEventListener("contextmenu", contextMenuBlock);
      overlayCanvas.addEventListener("contextmenu", contextMenuBlock);

      meshCanvas.addEventListener("pointerdown", (event) => {
        if (!appState.pose) return;
        event.preventDefault();
        meshCanvas.setPointerCapture(event.pointerId);
        appState.dragging = {
          canvas: "mesh",
          mode: "camera",
          x: event.clientX,
          y: event.clientY,
          pose: clonePose(appState.pose),
        };
      });
      overlayCanvas.addEventListener("pointerdown", (event) => {
        if (!appState.pose) return;
        event.preventDefault();
        overlayCanvas.setPointerCapture(event.pointerId);
        appState.dragging = {
          canvas: "overlay",
          mode: (event.button === 2 || event.altKey) ? "rotate" : "move",
          x: event.clientX,
          y: event.clientY,
          pose: clonePose(appState.pose),
        };
      });
      window.addEventListener("pointerup", () => {
        appState.dragging = null;
      });
      window.addEventListener("pointermove", (event) => {
        if (!appState.dragging || !appState.pose) return;
        const dx = event.clientX - appState.dragging.x;
        const dy = event.clientY - appState.dragging.y;
        if (appState.dragging.canvas === "mesh") {
          appState.pose.camera_yaw_deg = appState.dragging.pose.camera_yaw_deg + dx * 0.25;
          appState.pose.camera_pitch_deg = Math.max(-85, Math.min(85, appState.dragging.pose.camera_pitch_deg - dy * 0.20));
        } else if (!appState.stickerLocked) {
          if (appState.dragging.mode === "move") {
            appState.pose.sticker_center_x = appState.dragging.pose.sticker_center_x + dx;
            appState.pose.sticker_center_y = appState.dragging.pose.sticker_center_y + dy;
          } else {
            appState.pose.sticker_angle_deg = appState.dragging.pose.sticker_angle_deg + dx * 0.35;
          }
        }
        syncControlsFromPose();
        scheduleRender();
      });

      meshCanvas.addEventListener("wheel", (event) => {
        if (!appState.pose) return;
        event.preventDefault();
        if (event.shiftKey) {
          appState.pose.camera_fov_deg = Math.max(15, Math.min(100, appState.pose.camera_fov_deg + event.deltaY * 0.02));
        } else {
          const factor = Math.exp(event.deltaY * 0.0015);
          appState.pose.camera_radius = Math.max(0.05, appState.pose.camera_radius * factor);
        }
        syncControlsFromPose();
        scheduleRender();
      }, { passive: false });

      overlayCanvas.addEventListener("wheel", (event) => {
        if (!appState.pose || appState.stickerLocked) return;
        event.preventDefault();
        if (event.shiftKey) {
          appState.pose.sticker_opacity = Math.max(0, Math.min(1, appState.pose.sticker_opacity - event.deltaY * 0.001));
        } else {
          const factor = Math.exp(-event.deltaY * 0.0015);
          appState.pose.sticker_scale = Math.max(0.01, appState.pose.sticker_scale * factor);
        }
        syncControlsFromPose();
        scheduleRender();
      }, { passive: false });
    }

    function installKeyboard() {
      window.addEventListener("keydown", (event) => {
        if (event.isComposing || event.metaKey || event.ctrlKey) {
          return;
        }
        if (isTextEntryTarget(event.target)) {
          return;
        }
        const key = hotkeyName(event);
        if (!appState.pose) {
          if (key === "n") moveObject(1);
          if (key === "p") moveObject(-1);
          return;
        }

        let handled = true;
        switch (key) {
          case "i": appState.pose.camera_pitch_deg = Math.min(85, appState.pose.camera_pitch_deg + 1.2); break;
          case "m": appState.pose.camera_pitch_deg = Math.max(-85, appState.pose.camera_pitch_deg - 1.2); break;
          case "j": appState.pose.camera_yaw_deg -= 1.8; break;
          case "l": appState.pose.camera_yaw_deg += 1.8; break;
          case "u": appState.pose.camera_radius = Math.max(0.05, appState.pose.camera_radius * 0.94); break;
          case "o": appState.pose.camera_radius = appState.pose.camera_radius * 1.06; break;
          case "[": appState.pose.camera_fov_deg = Math.max(15, appState.pose.camera_fov_deg - 1.0); break;
          case "]": appState.pose.camera_fov_deg = Math.min(100, appState.pose.camera_fov_deg + 1.0); break;
          case "w": if (!appState.stickerLocked) appState.pose.sticker_center_y -= 10; break;
          case "s": if (!appState.stickerLocked) appState.pose.sticker_center_y += 10; break;
          case "a": if (!appState.stickerLocked) appState.pose.sticker_center_x -= 10; break;
          case "d": if (!appState.stickerLocked) appState.pose.sticker_center_x += 10; break;
          case "q": if (!appState.stickerLocked) appState.pose.sticker_angle_deg -= 1; break;
          case "e": if (!appState.stickerLocked) appState.pose.sticker_angle_deg += 1; break;
          case "z": if (!appState.stickerLocked) appState.pose.sticker_scale = Math.max(0.01, appState.pose.sticker_scale / 1.015); break;
          case "x": if (!appState.stickerLocked) appState.pose.sticker_scale *= 1.015; break;
          case "c": if (!appState.stickerLocked) appState.pose.sticker_opacity = Math.max(0, appState.pose.sticker_opacity - 0.03); break;
          case "v": if (!appState.stickerLocked) appState.pose.sticker_opacity = Math.min(1, appState.pose.sticker_opacity + 0.03); break;
          case "t":
            appState.stickerLocked = !appState.stickerLocked;
            break;
          case "b":
            if (currentObject().views.length > 1) {
              savePoseCache();
              appState.currentViewIdx = (appState.currentViewIdx + 1) % currentObject().views.length;
              appState.currentFrameIdx = 0;
              appState.pose = loadPoseCache();
              queueRender(appState.pose == null);
            }
            break;
          case ",":
            moveFrame(-1);
            break;
          case ".":
            moveFrame(1);
            break;
          case "n":
            moveObject(1);
            break;
          case "p":
            moveObject(-1);
            break;
          case "r":
            appState.pose = null;
            queueRender(true);
            break;
          case "f":
            finalizeObject();
            break;
          case "Enter":
            saveFrame(event.shiftKey);
            break;
          default:
            handled = false;
        }
        if (handled) {
          event.preventDefault();
          syncControlsFromPose();
          if (!["b", ",", ".", "n", "p", "r", "f", "Enter"].includes(key)) {
            scheduleRender();
          }
        }
      }, true);
    }

    function bindControls() {
      Object.entries(controls).forEach(([key, el]) => {
        el.addEventListener("input", () => {
          updatePoseFromControls();
          scheduleRender();
        });
      });

      document.getElementById("stickerLockCheckbox").addEventListener("change", (event) => {
        appState.stickerLocked = event.target.checked;
        syncControlsFromPose();
      });

      document.getElementById("saveBtn").addEventListener("click", () => saveFrame(false));
      document.getElementById("saveNextBtn").addEventListener("click", () => saveFrame(true));
      document.getElementById("resetBtn").addEventListener("click", () => {
        appState.pose = null;
        queueRender(true);
      });
      document.getElementById("finalizeBtn").addEventListener("click", () => finalizeObject());
      document.getElementById("rescanBtn").addEventListener("click", async () => {
        try {
          const response = await fetch("/api/bootstrap?refresh=1");
          const data = await response.json();
          appState.bootstrap = data;
          initializeFilters();
          status("Dataset rescanned.", "success");
          queueRender(true);
        } catch (err) {
          status(err.message, "error");
        }
      });

      objectSelect.addEventListener("change", () => {
        savePoseCache();
        appState.currentObjectId = objectSelect.value;
        appState.currentViewIdx = 0;
        appState.currentFrameIdx = 0;
        appState.pose = loadPoseCache();
        updateViewButtons();
        queueRender(appState.pose == null);
      });

      document.getElementById("prevObjectBtn").addEventListener("click", () => moveObject(-1));
      document.getElementById("nextObjectBtn").addEventListener("click", () => moveObject(1));
      document.getElementById("prevFrameBtn").addEventListener("click", () => moveFrame(-1));
      document.getElementById("nextFrameBtn").addEventListener("click", () => moveFrame(1));
      collectionFilter.addEventListener("change", () => {
        applyFilters();
        queueRender(true);
      });
      searchInput.addEventListener("input", () => {
        applyFilters();
        queueRender(true);
      });
      onlyModelCheckbox.addEventListener("change", () => {
        applyFilters();
        queueRender(true);
      });
    }

    function initializeFilters() {
      const collections = ["All", ...new Set(appState.bootstrap.objects.map((obj) => obj.collection))];
      collectionFilter.innerHTML = "";
      collections.forEach((name) => {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        collectionFilter.appendChild(opt);
      });
      collectionFilter.value = appState.bootstrap.defaults.collection || "All";
      searchInput.value = appState.bootstrap.defaults.object_filter || "";
      onlyModelCheckbox.checked = !!appState.bootstrap.defaults.only_with_model;
      applyFilters();
      const start = appState.bootstrap.defaults.start_object || "";
      if (start) {
        const match = appState.filteredObjects.find((obj) => obj.display_name.toLowerCase().includes(start.toLowerCase()));
        if (match) appState.currentObjectId = match.id;
      }
      if (!appState.currentObjectId && appState.filteredObjects.length) {
        appState.currentObjectId = appState.filteredObjects[0].id;
      }
      populateObjectSelect();
      updateViewButtons();
    }

    async function bootstrap() {
      try {
        const response = await fetch("/api/bootstrap");
        const data = await response.json();
        appState.bootstrap = data;
        initializeFilters();
        bindControls();
        installCanvasInteractions();
        installKeyboard();
        queueRender(true);
      } catch (err) {
        status(err.message, "error");
      }
    }

    bootstrap();
  </script>
</body>
</html>
"""


def create_app(service: DatasetCanvasService) -> Flask:
    app = Flask(__name__)

    def error_response(exc: Exception, code: int = 400):
        return jsonify({"error": str(exc)}), code

    @app.get("/")
    def index():
        return Response(INDEX_HTML, mimetype="text/html")

    @app.get("/api/bootstrap")
    def bootstrap():
        if request.args.get("refresh") == "1":
            service.refresh()
        return jsonify(
            {
                "objects": service.list_objects(),
                "defaults": {
                    "collection": service.args.collection,
                    "object_filter": service.args.object_filter,
                    "start_object": service.args.start_object,
                    "only_with_model": service.args.only_with_model,
                    "render_backend": service.args.render_backend,
                },
            }
        )

    @app.post("/api/render")
    def render():
        try:
            payload = request.get_json(force=True)
            data = service.build_context(
                object_id=payload["object_id"],
                view_idx=int(payload.get("view_idx", 0)),
                frame_idx=int(payload.get("frame_idx", 0)),
                pose_payload=payload.get("pose"),
            )
            return jsonify(data)
        except Exception as exc:
            return error_response(exc)

    @app.post("/api/save")
    def save():
        try:
            payload = request.get_json(force=True)
            data = service.save_frame(
                object_id=payload["object_id"],
                view_idx=int(payload.get("view_idx", 0)),
                frame_idx=int(payload.get("frame_idx", 0)),
                pose_payload=payload["pose"],
            )
            return jsonify(data)
        except Exception as exc:
            return error_response(exc)

    @app.post("/api/finalize")
    def finalize():
        try:
            payload = request.get_json(force=True)
            data = service.finalize_object(payload["object_id"])
            return jsonify(data)
        except Exception as exc:
            return error_response(exc)

    return app


def main() -> None:
    args = parse_args()
    service = DatasetCanvasService(args)
    app = create_app(service)
    print(f"Thermal UV canvas app running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=int(args.port), debug=False, threaded=True)


if __name__ == "__main__":
    main()
