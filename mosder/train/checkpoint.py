"""Atomic checkpoints, parameter snapshots, and reproducible resume state."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
from typing import Any, Final, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from .protocol import canonical_sha256


SCHEMA_VERSION: Final[str] = "mosder_checkpoint"


class CheckpointContractError(RuntimeError):
    """Checkpoint identity, tensor inventory, or resume state is invalid."""


NamedParameters = Sequence[tuple[str, nn.Parameter]]


def numeric_environment_snapshot() -> Mapping[str, Any]:
    """Return every Torch switch that can change the resumed CUDA update.

    This function is intentionally side-effect free.  The snapshot is bound
    into the runtime manifest, while ``configure_reproducible_numeric_environment``
    must run before the first CUDA query/allocation in a training process.
    """

    cuda_matmul = torch.backends.cuda.matmul
    return {
        "schema_version": "mosder_reproducible_numeric_environment_v1",
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_allow_tf32": bool(cuda_matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_fp16_reduced_precision_reduction": bool(
            cuda_matmul.allow_fp16_reduced_precision_reduction
        ),
        "matmul_allow_bf16_reduced_precision_reduction": bool(
            cuda_matmul.allow_bf16_reduced_precision_reduction
        ),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "deterministic_warn_only": bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        "deterministic_debug_mode": int(torch.get_deterministic_debug_mode()),
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp_enabled": bool(
            torch.backends.cuda.mem_efficient_sdp_enabled()
        ),
        "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
    }


def configure_reproducible_numeric_environment() -> Mapping[str, Any]:
    """Fail closed onto the numeric environment used by formal GPU runs."""

    if torch.cuda.is_initialized():
        raise CheckpointContractError(
            "numeric environment must be installed before CUDA initialization"
        )
    requested_workspace = ":4096:8"
    existing_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if existing_workspace not in {None, requested_workspace}:
        raise CheckpointContractError(
            "CUBLAS_WORKSPACE_CONFIG differs from the sealed numeric policy"
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = requested_workspace
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    observed = numeric_environment_snapshot()
    expected = {
        "cublas_workspace_config": requested_workspace,
        "float32_matmul_precision": "highest",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "matmul_allow_fp16_reduced_precision_reduction": False,
        "matmul_allow_bf16_reduced_precision_reduction": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "deterministic_algorithms": True,
        "deterministic_warn_only": False,
    }
    if any(observed.get(name) != value for name, value in expected.items()):
        raise CheckpointContractError(
            "failed to install the sealed reproducible numeric environment"
        )
    return observed


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_bytes(value: Tensor) -> bytes:
    tensor = value.detach().cpu().contiguous()
    # ``Tensor.view(dtype)`` rejects a zero-dimensional scalar when element
    # sizes differ.  Flatten first so scalars, BF16 tensors, and ordinary
    # matrices all use the same exact raw-byte representation.
    return tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")


def tensor_state_sha256(state: Mapping[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, Tensor):
            raise CheckpointContractError(f"non-tensor state value: {name}")
        header = {
            "name": name,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        encoded = str(canonical_sha256(header)).encode("ascii")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        raw = _tensor_bytes(value)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _validated_named_parameters(
    values: NamedParameters,
) -> tuple[tuple[str, nn.Parameter], ...]:
    entries = tuple(values)
    names = tuple(name for name, _ in entries)
    identities = tuple(id(parameter) for _, parameter in entries)
    if (
        not entries
        or any(not isinstance(name, str) or not name for name in names)
        or any(not isinstance(parameter, nn.Parameter) for _, parameter in entries)
        or len(names) != len(set(names))
        or len(identities) != len(set(identities))
    ):
        raise CheckpointContractError("method parameter inventory is invalid")
    return entries


def method_parameter_state(values: NamedParameters) -> Mapping[str, Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in _validated_named_parameters(values)
    }


def method_parameter_specs(values: NamedParameters) -> tuple[Mapping[str, Any], ...]:
    return tuple(
        {
            "name": name,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "numel": parameter.numel(),
        }
        for name, parameter in _validated_named_parameters(values)
    )


def load_method_parameter_state(
    values: NamedParameters,
    state: Mapping[str, Tensor],
) -> None:
    entries = _validated_named_parameters(values)
    if set(state) != {name for name, _ in entries}:
        raise CheckpointContractError("checkpoint method parameter names differ")
    with torch.no_grad():
        for name, parameter in entries:
            saved = state[name]
            if (
                not isinstance(saved, Tensor)
                or tuple(saved.shape) != tuple(parameter.shape)
                or saved.dtype != parameter.dtype
                or not bool(torch.isfinite(saved).all())
            ):
                raise CheckpointContractError(
                    f"checkpoint tensor spec/non-finite value differs: {name}"
                )
            parameter.copy_(saved.to(device=parameter.device))


def capture_rng_state() -> Mapping[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "schema_version": "mosder_rng_state_v1",
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(numpy_state[0]),
            "keys_uint32": torch.from_numpy(numpy_state[1].copy()),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [value.clone() for value in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
        "cuda_device_count": torch.cuda.device_count()
        if torch.cuda.is_available()
        else 0,
    }


def restore_rng_state(value: Mapping[str, Any]) -> None:
    if (
        set(value)
        != {
            "schema_version",
            "python",
            "numpy",
            "torch_cpu",
            "torch_cuda",
            "cuda_device_count",
        }
        or value.get("schema_version") != "mosder_rng_state_v1"
    ):
        raise CheckpointContractError("checkpoint RNG fields differ")
    numpy_state = value.get("numpy")
    if not isinstance(numpy_state, Mapping) or set(numpy_state) != {
        "bit_generator",
        "keys_uint32",
        "position",
        "has_gauss",
        "cached_gaussian",
    }:
        raise CheckpointContractError("checkpoint NumPy RNG state differs")
    keys = numpy_state["keys_uint32"]
    if not isinstance(keys, Tensor) or keys.dtype != torch.uint32 or keys.ndim != 1:
        raise CheckpointContractError("checkpoint NumPy RNG keys are invalid")
    expected_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if value.get("cuda_device_count") != expected_cuda:
        raise CheckpointContractError("checkpoint CUDA RNG device count differs")
    cuda_state = value.get("torch_cuda")
    if not isinstance(cuda_state, list) or len(cuda_state) != expected_cuda:
        raise CheckpointContractError("checkpoint CUDA RNG state count differs")
    random.setstate(value["python"])
    np.random.set_state(
        (
            str(numpy_state["bit_generator"]),
            keys.cpu().numpy().copy(),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    cpu_state = value.get("torch_cpu")
    if not isinstance(cpu_state, Tensor) or cpu_state.dtype != torch.uint8:
        raise CheckpointContractError("checkpoint Torch CPU RNG state is invalid")
    torch.set_rng_state(cpu_state.cpu())
    if expected_cuda:
        if any(
            not isinstance(item, Tensor) or item.dtype != torch.uint8
            for item in cuda_state
        ):
            raise CheckpointContractError("checkpoint Torch CUDA RNG state is invalid")
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_state])


def set_global_seed(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise CheckpointContractError("seed must be a nonnegative int")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
