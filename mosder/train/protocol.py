"""Portable training settings; no server-specific launch state."""

from dataclasses import dataclass
import hashlib
import json

STAGES = ("F", "G", "R")


def canonical_sha256(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class RunProtocol:
    warmup_fraction: float = 0.05
    cosine_floor: float = 0.1
    gradient_clip_max_norm: float = 1.0
