#!/usr/bin/env python3
"""
RunPod Serverless handler — base64 image → base64 GLB.

The pipeline is loaded once at worker startup (module level) so subsequent
requests within the same worker instance reuse the warm model.

---- Request format ----
{
    "input": {
        "image": "<base64-encoded image bytes>",   // required
        "resolution": "1024_cascade",              // optional (default: 1024_cascade)
        "seed": 42                                 // optional (default: 42)
    }
}

Valid resolution values:
    "512"            Fastest, lower quality
    "1024"           Direct 1024 pass
    "1024_cascade"   Best quality/speed balance (default)
    "1536_cascade"   Highest quality, slowest

---- Response format (success) ----
{
    "glb_base64": "<base64-encoded GLB bytes>"
}

---- Response format (error) ----
{
    "error": "<error message>"
}
"""
from __future__ import annotations

import os
# Must be set before any OpenCV / OpenGL import
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import base64
import io
import sys
import tempfile
import time
import traceback

# Ensure the repo root (parent of this deployment/ folder) is on sys.path
# so `trellis2` and `o_voxel` are importable without pip-installing them.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import runpod
from PIL import Image

from trellis2.pipelines import Trellis2ImageTo3DPipeline
import o_voxel


WEIGHTS_PATH = os.environ.get("WEIGHTS_PATH", "microsoft/TRELLIS.2-4B")

VALID_RESOLUTIONS = ("512", "1024", "1024_cascade", "1536_cascade")
DEFAULT_RESOLUTION = "1024_cascade"

GLB_EXPORT_PARAMS = dict(
    aabb              = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target = 1_000_000,
    texture_size      = 4096,
    remesh            = True,
    remesh_band       = 1,
    remesh_project    = 0,
    verbose           = False,  # suppress per-step logs in serverless output
)


# ---------------------------------------------------------------------------
# One-time startup: load the pipeline when the worker process starts.
# This is intentionally at module level so RunPod reuses it across requests.
# ---------------------------------------------------------------------------
print(f"[startup] Loading TRELLIS.2 pipeline from: {WEIGHTS_PATH}")
_t0 = time.time()
pipeline = Trellis2ImageTo3DPipeline.from_pretrained(WEIGHTS_PATH)
pipeline.cuda()
print(f"[startup] Pipeline ready in {time.time() - _t0:.1f}s")


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------
def handler(job: dict) -> dict:
    """
    RunPod serverless handler.

    Args:
        job: RunPod job dict with a 'input' key.

    Returns:
        dict with 'glb_base64' on success, or 'error' on failure.
    """
    try:
        job_input = job.get("input", {})

        # --- Validate image input ---
        if "image" not in job_input:
            return {"error": "Missing required field: 'image' (base64-encoded image bytes)"}

        try:
            img_bytes = base64.b64decode(job_input["image"])
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            return {"error": f"Invalid image data: {e}"}

        # --- Optional parameters ---
        resolution = job_input.get("resolution", DEFAULT_RESOLUTION)
        if resolution not in VALID_RESOLUTIONS:
            return {
                "error": (
                    f"Invalid resolution '{resolution}'. "
                    f"Must be one of: {', '.join(VALID_RESOLUTIONS)}"
                )
            }

        seed = int(job_input.get("seed", 42))

        # --- Inference ---
        print(f"[job] resolution={resolution}  seed={seed}  "
              f"image_size={image.size}  mode={image.mode}")
        torch.cuda.empty_cache()
        t_infer = time.time()

        mesh = pipeline.run(
            image,
            seed=seed,
            pipeline_type=resolution,
        )[0]

        print(f"[job] Inference done in {time.time() - t_infer:.1f}s")

        mesh.simplify(16_777_216)  # nvdiffrast face limit

        # --- Export GLB ---
        t_export = time.time()
        glb = o_voxel.postprocess.to_glb(
            vertices    = mesh.vertices,
            faces       = mesh.faces,
            attr_volume = mesh.attrs,
            coords      = mesh.coords,
            attr_layout = mesh.layout,
            voxel_size  = mesh.voxel_size,
            **GLB_EXPORT_PARAMS,
        )

        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
            tmp_path = f.name
        try:
            glb.export(tmp_path, extension_webp=True)
            with open(tmp_path, "rb") as f:
                glb_bytes = f.read()
        finally:
            os.unlink(tmp_path)

        glb_b64 = base64.b64encode(glb_bytes).decode("utf-8")
        print(f"[job] GLB exported in {time.time() - t_export:.1f}s  "
              f"size={len(glb_bytes) / 1024:.0f}KB")

        torch.cuda.empty_cache()
        return {"glb_base64": glb_b64}

    except Exception:
        err = traceback.format_exc()
        print(f"[job] ERROR:\n{err}")
        torch.cuda.empty_cache()
        return {"error": err}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})


