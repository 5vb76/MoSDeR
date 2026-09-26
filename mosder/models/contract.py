"""Dimensions and defaults of the released MoSDeR architecture."""

from typing import Final, Mapping

PUBLIC_METHOD_NAME = "MoSDeR"
ARCHITECTURE_VERSION = "MoSDeR-v1"
METHOD_SPEC_ID = "mosder_method_spec_v1"
TARGET_FAMILIES: Final[tuple[str, ...]] = (
    "qwen3_vl_8b",
    "molmo2_o_7b",
    "nvila_lite_8b",
)
# Backend family allowlist.
SUPPORTED_FAMILIES: Final[tuple[str, ...]] = TARGET_FAMILIES
DISPLAY_NAMES: Final[Mapping[str, str]] = {
    "qwen3_vl_8b": "Qwen3-VL-8B",
    "molmo2_o_7b": "Molmo2-O-7B",
    "nvila_lite_8b": "NVILA-Lite-8B",
}
FACTORSPAN_LAYERS: Final[Mapping[str, tuple[int, ...]]] = {
    "qwen3_vl_8b": (31, 32, 33, 34),
    "molmo2_o_7b": (27, 28, 29, 30),
    "nvila_lite_8b": (23, 24, 25, 26),
}

RGB_FRAME_COUNT: Final[int] = 20
TEMPORAL_UNITS: Final[int] = 10
SOURCE_RANK: Final[int] = 32
TRILORA_RANK: Final[int] = 8
TRILORA_ALPHA: Final[float] = 16.0
TRILORA_DROPOUT: Final[float] = 0.0
BASE_SOURCE_RESIDUAL_SCALE: Final[float] = 0.05
EXPLICIT_RESIDUAL_RANK: Final[int] = 16
EXPLICIT_BRANCH_MAX_ABS_DELTA: Final[float] = 0.10

STATE_ORDER: Final[tuple[str, ...]] = (
    "neither",
    "camera_only",
    "object_only",
    "both",
)
STATE_FACTORS: Final[Mapping[str, tuple[bool, bool]]] = {
    "neither": (False, False),
    "camera_only": (True, False),
    "object_only": (False, True),
    "both": (True, True),
}
DECISION_RULE: Final[str] = "q_c>0_and_q_o>0_zero_is_static"

LANGUAGE_SCHEMA_LINES: Final[tuple[str, ...]] = (
    "Camera:",
    "Object:",
    "State:",
    "Description:",
)
