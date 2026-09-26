"""QA and source-rehearsal updates with a frozen backbone and query router."""

from contextlib import contextmanager
import numpy as np
import torch
from mosder.models.language import canonical_answer
from mosder.models.routing import FactorRoute
from mosder.train.engine import all_method_parameters, strict_clip_grad_norm_
from .soft_query_backend import VideoQuery20Request
from .soft_query_router import SoftRoutingOutput, box_grid_occupancy, pool_soft_sources


def configure_qa_update(backend):
    """Enable all MoSDeR owners except the two factor-decision biases."""
    entries = all_method_parameters(backend)
    excluded = {id(p) for p in backend.factor_decision.parameters()}
    trainable = tuple((name, p) for name, p in entries if id(p) not in excluded)
    for p in backend.model.parameters():
        p.requires_grad_(False)
        p.grad = None
    for _, p in trainable:
        p.requires_grad_(True)
    backend.query_router.eval()
    if any(p.requires_grad for p in backend.query_router.parameters()):
        raise ValueError("the separately trained query router must remain frozen")
    return trainable


@contextmanager
def source_rehearsal_request(backend, request):
    """Use the source example's known boxes for training-only soft pooling."""
    validated = request.validated()
    width, height = validated.width, validated.height
    previous = backend.query_router.forward

    def oracle(tokens, query_embedding, *, mode="query"):
        del query_embedding, mode
        h, w = tokens.shape[1:3]
        weights = torch.stack(
            [
                box_grid_occupancy(
                    np.asarray(box) / [width, height, width, height],
                    h,
                    w,
                    device=tokens.device,
                )
                for box in validated.boxes_xyxy
            ]
        )
        if tokens.shape[0] == 10:
            weights = weights.reshape(10, 2, h, w).mean(1)
        target, context, units, unit_weights = pool_soft_sources(tokens, weights)
        return SoftRoutingOutput(
            torch.zeros_like(weights),
            weights,
            1 - weights,
            target,
            context,
            units,
            unit_weights,
        )

    backend.query_router.forward = oracle
    try:
        yield VideoQuery20Request(
            validated.frames,
            validated.timestamps_ns,
            validated.prompt,
            validated.request_id,
            validated.prompt,
        )
    finally:
        backend.query_router.forward = previous


def qa_rehearsal_step(
    backend,
    optimizer,
    trainable,
    qa_examples,
    source_examples,
    rehearsal_weight=0.25,
    clip_norm=1.0,
):
    """One update: eight (request, answer) QA pairs and two (request, state) pairs.

    The caller supplies training examples only. QA questions/options retain their
    original wording; query-router stems must exclude choices and answer text.
    """
    if len(qa_examples) != 8 or len(source_examples) != 2:
        raise ValueError("the downstream recipe accumulates 8 QA + 2 source examples")
    optimizer.zero_grad(set_to_none=True)
    qa_losses, source_losses = [], []
    for index, (request, answer) in enumerate(qa_examples):
        score = backend.teacher_forced_loss(
            request, answer, route=FactorRoute.FULL_LANGUAGE
        )
        loss = -score.token_log_probabilities.mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite QA loss")
        (loss / 8).backward()
        qa_losses.append(float(loss.detach()))
        if (index + 1) % 4 == 0:
            source_request, state = source_examples[index // 4]
            with source_rehearsal_request(backend, source_request) as source:
                score = backend.teacher_forced_loss(
                    source, canonical_answer(state), route=FactorRoute.FULL_LANGUAGE
                )
                loss = -score.token_log_probabilities.mean()
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite source loss")
                (loss * rehearsal_weight / 2).backward()
                source_losses.append(float(loss.detach()))
    allowed = {id(p) for _, p in trainable}
    if any(
        p.grad is not None and id(p) not in allowed for p in backend.model.parameters()
    ):
        raise ValueError("gradient reached a frozen parameter")
    audit = strict_clip_grad_norm_(trainable, max_norm=clip_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "qa_loss": sum(qa_losses) / 8,
        "source_loss": sum(source_losses) / 2,
        "rehearsal_weight": rehearsal_weight,
        "gradient_clip": audit.as_dict(),
    }
