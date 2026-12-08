from __future__ import annotations

"""Deterministic, on-the-fly image degradation runner."""

import hashlib
import io
import json
import logging
import math
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from runner_wrapper.job_logging import tee_job_output
from runner_wrapper.measurements import ResourceMonitor

logger = logging.getLogger("runner_wrapper.adapter")

SUPPORTED_DEGRADATIONS = (
    "none",
    "gaussian_blur",
    "gaussian_noise",
    "exposure",
    "contrast",
    "jpeg",
    "downsample",
)


def event_message(event: str, **fields: object) -> str:
    return json.dumps({"event": event, **fields}, sort_keys=True)


def _timestamp(value: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(value))


def _safe_name(value: Any, fallback: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(value or "").strip()).strip("-._")
    return name or fallback


def _variant_key(degradation: dict[str, Any], job_id: str) -> str:
    encoded = json.dumps(
        [job_id, degradation],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"{degradation['degradation']}-{digest}"


def _request_variant_key(job_request: dict[str, Any]) -> str:
    job = job_request.get("job")
    job = job if isinstance(job, dict) else {}
    job_id = str(job.get("job_id") or uuid4().hex)
    try:
        degradation = _degradation(job.get("parameters") or {})
        if (
            degradation["degradation"] == "gaussian_blur"
            and degradation.get("wrap_horizontal") is None
        ):
            degradation["wrap_horizontal"] = _is_equirectangular(
                job.get("primary_sample_metadata")
            )
        return _variant_key(degradation, job_id)
    except Exception:
        return f"invalid-{hashlib.sha256(job_id.encode()).hexdigest()[:16]}"


def _normalize_inputs(raw_inputs: Any) -> dict[str, dict[str, dict[str, Any]]]:
    if raw_inputs is None:
        return {}
    if not isinstance(raw_inputs, dict):
        raise ValueError("inputs must be an object")

    normalized: dict[str, dict[str, dict[str, Any]]] = {}
    for raw_role, raw_samples in raw_inputs.items():
        role = str(raw_role).strip()
        if not role or not isinstance(raw_samples, dict):
            raise ValueError("each input role must contain a sample mapping")
        samples: dict[str, dict[str, Any]] = {}
        for raw_sample_id, raw_sample_data in raw_samples.items():
            sample_id = str(raw_sample_id).strip()
            if not sample_id or not isinstance(raw_sample_data, dict):
                raise ValueError(f"inputs.{role} must map sample ids to data mappings")
            sample_data: dict[str, Any] = {}
            for raw_data_type, value in raw_sample_data.items():
                data_type = str(raw_data_type).strip()
                if not data_type:
                    raise ValueError(f"inputs.{role}.{sample_id} contains an empty data type")
                sample_data[data_type] = value.strip() if isinstance(value, str) else value
            if sample_data:
                samples[sample_id] = sample_data
        if samples:
            normalized[role] = samples
    return normalized


def _required_image(sample_data: Any, field_name: str) -> Path:
    if not isinstance(sample_data, dict):
        raise ValueError(f"{field_name.rsplit('.', 1)[0]} must be an object")
    raw_path = sample_data.get("image")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{field_name} must be a non-empty path")
    path = Path(raw_path.strip())
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} not found: {path}")
    return path


def _number(
    value: Any,
    field_name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    if minimum is not None and number < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}")
    return number


def _integer(
    value: Any,
    field_name: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    if value < minimum or value > maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}")
    return value


def _degradation(parameters: Any) -> dict[str, Any]:
    if not isinstance(parameters, dict):
        raise ValueError("job.parameters must be an object")
    degradation_type = str(parameters.get("degradation") or "none").strip().lower()
    if degradation_type not in SUPPORTED_DEGRADATIONS:
        raise ValueError(
            f"unsupported degradation {degradation_type!r}; choose from "
            f"{', '.join(SUPPORTED_DEGRADATIONS)}"
        )
    degradation: dict[str, Any] = {"degradation": degradation_type}
    if "id" in parameters:
        degradation_id = parameters["id"]
        if not isinstance(degradation_id, str) or not degradation_id.strip():
            raise ValueError("job.parameters.id must be a non-empty string")
        degradation["id"] = degradation_id.strip()

    supported_fields = {
        "degradation",
        "id",
        "sigma_px",
        "wrap_horizontal",
        "std",
        "seed",
        "stops",
        "factor",
        "quality",
        "scale",
    }
    unknown_fields = sorted(set(parameters) - supported_fields)
    if unknown_fields:
        raise ValueError(
            f"job.parameters contains unsupported fields: {', '.join(unknown_fields)}"
        )

    if degradation_type == "gaussian_blur":
        degradation["sigma_px"] = _number(
            parameters.get("sigma_px", 0.0),
            "job.parameters.sigma_px",
            minimum=0.0,
        )
        wrap_horizontal = parameters.get("wrap_horizontal", "auto")
        if isinstance(wrap_horizontal, str):
            wrap_values = {"auto": None, "true": True, "false": False}
            try:
                wrap_horizontal = wrap_values[wrap_horizontal.strip().lower()]
            except KeyError as exc:
                raise ValueError(
                    "job.parameters.wrap_horizontal must be auto, true, or false"
                ) from exc
        elif not isinstance(wrap_horizontal, bool):
            raise ValueError(
                "job.parameters.wrap_horizontal must be auto, true, or false"
            )
        degradation["wrap_horizontal"] = wrap_horizontal
    elif degradation_type == "gaussian_noise":
        degradation["std"] = _number(
            parameters.get("std", 0.0),
            "job.parameters.std",
            minimum=0.0,
            maximum=1.0,
        )
        degradation["seed"] = _integer(
            parameters.get("seed", 0),
            "job.parameters.seed",
            minimum=0,
            maximum=2**32 - 1,
        )
    elif degradation_type == "exposure":
        degradation["stops"] = _number(
            parameters.get("stops", 0.0),
            "job.parameters.stops",
        )
    elif degradation_type == "contrast":
        degradation["factor"] = _number(
            parameters.get("factor", 1.0),
            "job.parameters.factor",
            minimum=0.0,
        )
    elif degradation_type == "jpeg":
        degradation["quality"] = _integer(
            parameters.get("quality", 95),
            "job.parameters.quality",
            minimum=1,
            maximum=100,
        )
    elif degradation_type == "downsample":
        degradation["scale"] = _number(
            parameters.get("scale", 1.0),
            "job.parameters.scale",
            minimum=1e-9,
            maximum=1.0,
        )
    return degradation


def _is_equirectangular(metadata: Any) -> bool:
    if not isinstance(metadata, dict):
        return False
    projection = str(metadata.get("projection") or "").strip().lower()
    return projection in {"equirectangular", "erp", "panorama"}


def _gaussian_blur(
    image: Image.Image,
    sigma_px: float,
    *,
    wrap_horizontal: bool,
) -> Image.Image:
    if sigma_px == 0:
        return image.copy()
    blur = ImageFilter.GaussianBlur(radius=sigma_px)
    if not wrap_horizontal:
        return image.filter(blur)
    width, height = image.size
    tiled = Image.new("RGB", (width * 3, height))
    tiled.paste(image, (0, 0))
    tiled.paste(image, (width, 0))
    tiled.paste(image, (width * 2, 0))
    return tiled.filter(blur).crop((width, 0, width * 2, height))


def _srgb_to_linear(array: np.ndarray) -> np.ndarray:
    return np.where(
        array <= 0.04045,
        array / 12.92,
        ((array + 0.055) / 1.055) ** 2.4,
    )


def _linear_to_srgb(array: np.ndarray) -> np.ndarray:
    return np.where(
        array <= 0.0031308,
        array * 12.92,
        1.055 * np.power(array, 1.0 / 2.4) - 0.055,
    )


def _from_normalized_rgb(array: np.ndarray) -> Image.Image:
    pixels = np.clip(array * 255.0, 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def _apply_degradation(
    image: Image.Image,
    degradation: dict[str, Any],
    *,
    metadata: Any,
) -> Image.Image:
    degradation_type = degradation["degradation"]
    if degradation_type == "none":
        return image.copy()
    if degradation_type == "gaussian_blur":
        wrap_horizontal = degradation.get("wrap_horizontal")
        if wrap_horizontal is None:
            wrap_horizontal = _is_equirectangular(metadata)
        return _gaussian_blur(
            image,
            degradation["sigma_px"],
            wrap_horizontal=wrap_horizontal,
        )
    if degradation_type == "gaussian_noise":
        array = np.asarray(image, dtype=np.float32) / 255.0
        generator = np.random.default_rng(degradation["seed"])
        noise = generator.normal(0.0, degradation["std"], size=array.shape)
        return _from_normalized_rgb(np.clip(array + noise, 0.0, 1.0))
    if degradation_type == "exposure":
        array = np.asarray(image, dtype=np.float32) / 255.0
        linear = _srgb_to_linear(array)
        exposed = np.clip(linear * (2.0 ** degradation["stops"]), 0.0, 1.0)
        return _from_normalized_rgb(_linear_to_srgb(exposed))
    if degradation_type == "contrast":
        return ImageEnhance.Contrast(image).enhance(degradation["factor"])
    if degradation_type == "jpeg":
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=degradation["quality"])
        encoded.seek(0)
        with Image.open(encoded) as decoded:
            return decoded.convert("RGB").copy()
    if degradation_type == "downsample":
        scale = degradation["scale"]
        if scale == 1.0:
            return image.copy()
        width, height = image.size
        reduced_size = (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        )
        reduced = image.resize(reduced_size, Image.Resampling.LANCZOS)
        return reduced.resize((width, height), Image.Resampling.LANCZOS)
    raise AssertionError(f"unhandled degradation type: {degradation_type}")


def _write_metrics_file(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def run_job(job_request: dict[str, Any]) -> dict[str, Any]:
    started_at = time.time()
    workspace_root = Path(job_request["runtime"]["workspace_dir"])
    workspace_root.mkdir(parents=True, exist_ok=True)
    variant = _request_variant_key(job_request)
    log_name = f"runner-{variant}.log"
    with tee_job_output(workspace_root / log_name):
        return _run_job_logged(
            job_request,
            started_at,
            workspace_root,
            variant,
            log_name,
        )


def _run_job_logged(
    job_request: dict[str, Any],
    started_at: float,
    workspace_root: Path,
    variant: str,
    log_name: str,
) -> dict[str, Any]:
    metrics_name = f"metrics-{variant}.json"
    metrics_path = workspace_root / metrics_name
    monitor: ResourceMonitor | None = None
    inputs: dict[str, dict[str, dict[str, Any]]] = {}
    parameters: dict[str, Any] = {}

    try:
        job = job_request["job"]
        inputs = _normalize_inputs(job_request.get("inputs"))
        primary_sample = str(job["primary_sample"])
        data_samples = inputs.get("data", {})
        if primary_sample not in data_samples:
            raise ValueError(f"primary sample not found in inputs.data: {primary_sample}")
        input_path = _required_image(
            data_samples[primary_sample],
            f"inputs.data.{primary_sample}.image",
        )
        raw_parameters = job.get("parameters") or {}
        if not isinstance(raw_parameters, dict):
            raise ValueError("job.parameters must be an object")
        parameters = dict(raw_parameters)
        degradation = _degradation(parameters)
        if (
            degradation["degradation"] == "gaussian_blur"
            and degradation.get("wrap_horizontal") is None
        ):
            degradation["wrap_horizontal"] = _is_equirectangular(
                job.get("primary_sample_metadata")
            )
        parameters = degradation

        monitor = ResourceMonitor(
            sample_data={f"data.{primary_sample}.image": str(input_path)},
            output_dir=workspace_root,
        )
        monitor.start()
        logger.info(
            event_message(
                "image_degradation_started",
                job_id=job["job_id"],
                sample=primary_sample,
                degradation=degradation,
            )
        )

        with Image.open(input_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        result_image = _apply_degradation(
            image,
            degradation,
            metadata=job.get("primary_sample_metadata"),
        )
        image_name = f"{_safe_name(primary_sample, 'sample')}-{variant}.png"
        image_path = workspace_root / image_name
        result_image.save(image_path, format="PNG", compress_level=6)
        output_files = {primary_sample: {"image": image_path.name}}

        resource_metrics = monitor.stop()
        monitor = None
        completed_at = time.time()
        report: dict[str, Any] = {
            "inputs": inputs,
            "output_files": output_files,
            "parameters": parameters,
        }
        if resource_metrics:
            report["resource_metrics"] = resource_metrics
        _write_metrics_file(metrics_path, report)
        logger.info(
            event_message(
                "image_degradation_completed",
                job_id=job["job_id"],
                sample=primary_sample,
                output=image_path.name,
            )
        )
        return {
            "status": "completed",
            "started_at": _timestamp(started_at),
            "completed_at": _timestamp(completed_at),
            "output_files": output_files,
            "metrics": resource_metrics,
            "artifacts": [
                {"artifact_type": "job_log", "path": log_name},
                {"artifact_type": "metric_summary", "path": metrics_name},
            ],
            "failure": None,
        }
    except Exception as exc:
        resource_metrics = monitor.stop() if monitor is not None else []
        completed_at = time.time()
        print(f"image degradation failed: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        _write_metrics_file(
            metrics_path,
            {
                "inputs": inputs,
                **({"parameters": parameters} if parameters else {}),
                "status": "failed",
                "error": str(exc),
                "resource_metrics": resource_metrics,
            },
        )
        return {
            "status": "failed",
            "started_at": _timestamp(started_at),
            "completed_at": _timestamp(completed_at),
            "metrics": resource_metrics,
            "artifacts": [
                {"artifact_type": "job_log", "path": log_name},
                {"artifact_type": "metric_summary", "path": metrics_name},
            ],
            "failure": {
                "code": "IMAGE_DEGRADATION_ERROR",
                "message": str(exc),
                "retryable": False,
                "stage": "adapter",
            },
        }
