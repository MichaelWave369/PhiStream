"""Offline R002 declaration review. No device access or execution."""
import argparse
import json
import re
from pathlib import Path

FIELDS = {"schema", "upstream_commit", "gpu", "environment", "driver",
          "cuda_toolkit", "free_vram_mib", "source_reviewed"}
GPU = {"RTX 5070", "RTX 3060"}
ENV = {"linux-x86_64", "wsl2-x86_64"}

def review(data):
    errors = []
    if not isinstance(data, dict) or set(data) != FIELDS:
        errors.append("invalid_fields")
    else:
        if data["schema"] != "PHI_GPU_COMPILE_PREFLIGHT_V1":
            errors.append("schema")
        if not isinstance(data["upstream_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", data["upstream_commit"]):
            errors.append("upstream_commit")
        if not isinstance(data["gpu"], str) or data["gpu"] not in GPU:
            errors.append("gpu")
        if not isinstance(data["environment"], str) or data["environment"] not in ENV:
            errors.append("environment")
        for key in ("driver", "cuda_toolkit"):
            if not isinstance(data[key], str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", data[key]):
                errors.append(key)
        if type(data["free_vram_mib"]) is not int or not 0 < data["free_vram_mib"] <= 12288:
            errors.append("free_vram_mib")
        if data["source_reviewed"] is not True:
            errors.append("source_reviewed")
    return {"schema": "PHI_GPU_COMPILE_PREFLIGHT_REVIEW_V1",
            "status": "INVALID_DECLARATION" if errors else "DECLARATION_ONLY",
            "errors": errors, "hardware_verified": False,
            "execution_authorized": False,
            "next_gate": "operator_approved_local_preflight"}

def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("declaration", type=Path)
    args = parser.parse_args()
    try:
        with args.declaration.open("rb") as stream:
            raw = stream.read(16385)
        if len(raw) > 16384:
            raise ValueError("oversize")
        result = review(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError):
        result = review(None)
    print(json.dumps(result, sort_keys=True))
    return 2 if result["errors"] else 0

if __name__ == "__main__":
    raise SystemExit(main())
