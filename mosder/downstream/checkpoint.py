"""Load the trained source modules and frozen query router for downstream QA."""

import torch
from mosder.train.checkpoint import load_method_parameter_state
from mosder.train.engine import all_method_parameters
from .soft_query_backend import assemble_soft_query_backend
from .soft_query_router import SoftQueryRouter


def load_downstream_backend(fresh_base, checkpoint):
    """Preserve each stored adapter's dtype when loading archived QA weights."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload["method_state"]
    router_state = payload["router_state"]
    rank, width = router_state["visual_key.weight"].shape
    if width != fresh_base.binding.hidden_size:
        raise ValueError("router checkpoint width differs from backbone")
    router = SoftQueryRouter(width, rank=rank)
    router.load_state_dict(router_state, strict=True)
    backend = assemble_soft_query_backend(fresh_base, router)
    try:
        entries = all_method_parameters(backend)
        if {name for name, _ in entries} != set(state):
            raise ValueError("downstream method checkpoint names differ")
        # This happens before optimizer construction; master dtypes are checkpoint data.
        for name, parameter in entries:
            saved = state[name]
            if (
                saved.shape != parameter.shape
                or saved.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or not bool(torch.isfinite(saved).all())
            ):
                raise ValueError(f"invalid downstream checkpoint tensor: {name}")
            if saved.dtype != parameter.dtype:
                parameter.data = parameter.data.to(dtype=saved.dtype)
        load_method_parameter_state(entries, state)
        for parameter in backend.model.parameters():
            parameter.requires_grad_(False)
        backend.model.eval()
        return backend
    except Exception:
        backend.close()
        raise
