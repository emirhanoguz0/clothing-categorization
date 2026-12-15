"""Read-only view identities for saved reports; never creates dataset/reviewer IDs.

Legacy EXP-013 has row associations but no detector-run identity. Its local view
key is deliberately NOT a garment_id. Optional caller-supplied source context
can verify F01 identities and project an unchanged E02 observation into the view.
"""
from __future__ import annotations

from copy import deepcopy
import math

from src.model_contracts.identity import make_binding
from .observation import validate_observation


def model_rows(instance: dict, model: str) -> list:
    packet = instance.get(model)
    if not isinstance(packet, dict):
        raise ValueError(f"Missing {model} packet")
    if packet.get("status") in {"unavailable", "error", "failed"}:
        if packet.get("predictions") not in (None, []):
            raise ValueError(f"Failed {model} contains predictions")
        return []
    return packet.get("predictions")


def valid_bbox(value: object) -> bool:
    return (isinstance(value, list) and len(value) == 4
            and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in value)
            and value[0] < value[2] and value[1] < value[3])


def focus_states(report: dict, context: dict | None = None) -> dict:
    """Return per-(sample,index) state without mutating any input artifacts.

    context[sample_id] = {source_sha256, detector_run_id, observation?}.
    Context is supplied by the artifact owner, never inferred from filenames,
    checkpoint hashes, dataset IDs, list positions or detector confidence.
    """
    context = {} if context is None else context
    if not isinstance(context, dict):
        raise ValueError("Invalid source context")
    images = {image["sample_id"]: image for image in report["images"]}
    if set(context) - set(images):
        raise ValueError("Unknown image context")
    states, seen = {}, set()
    for row in report["instances"]:
        sid, index = row["sample_id"], row["instance_index"]
        key = (sid, index)
        if key in states:
            raise ValueError("Duplicate view identity")
        binding, observation = None, None
        ctx = context.get(sid)
        if ctx is not None:
            binding = make_binding(ctx["source_sha256"], ctx["detector_run_id"], index)
            recorded_sha = images[sid].get("source_sha256", report.get("source_image_sha256"))
            if recorded_sha is None or recorded_sha != ctx["source_sha256"]:
                raise ValueError("Source image SHA mismatch or missing")
            if binding["garment_id"] in seen:
                raise ValueError("Duplicate garment_id across samples")
            seen.add(binding["garment_id"])
            if "observation" in ctx:
                obs = validate_observation(ctx["observation"])
                if obs["image_id"] != binding["image_id"]:
                    raise ValueError("E02 image identity mismatch")
                expected = {make_binding(ctx["source_sha256"], ctx["detector_run_id"], r["instance_index"])["garment_id"]
                            for r in report["instances"] if r["sample_id"] == sid}
                if {g["garment_id"] for g in obs["instances"]} != expected:
                    raise ValueError("E02 garment identity mismatch")
                observation = next(g for g in obs["instances"] if g["garment_id"] == binding["garment_id"])
                detector, source = observation["detector"], row["segmentation"]
                if (detector["category_name"] != source["class_name"]
                        or detector["bbox_xyxy"] != source.get("bbox_xyxy")
                        or detector["score"] != source["confidence"]):
                    raise ValueError("E02 detector attribution mismatch")
        # Explicit binding evidence must agree, including each model packet.
        for component in (row, row["segmentation"], row.get("dinov2", {}), row.get("efficientnet", {})):
            if "binding" in component and (binding is None or component["binding"] != binding):
                raise ValueError("Component binding mismatch or unverified")
        if "garment_id" in row and (binding is None or row["garment_id"] != binding["garment_id"]):
            raise ValueError("Recorded garment_id mismatch or unverified")
        states[key] = dict(viewKey=binding["garment_id"] if binding else f"{sid}#{index}",
                           garmentId=binding["garment_id"] if binding else None,
                           identityStatus="source-bound" if binding else "unknown — legacy index association only",
                           subtype=deepcopy(observation["subtype"]) if observation else {"status": "unavailable"},
                           warnings=deepcopy(observation["warnings"]) if observation else [])
    return states
