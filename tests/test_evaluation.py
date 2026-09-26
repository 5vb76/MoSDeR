import json
from types import SimpleNamespace
import numpy as np
import pytest
from mosder.data import MotionDataset
from mosder.evaluation import qa_answer, summarize
from mosder.models.contract import STATE_FACTORS
from mosder.models.language import canonical_answer
from mosder.train.sampler import PlannedEpochSampler, SampleRef, SamplerContractError
from mosder.cli import evaluate


@pytest.mark.parametrize("state", STATE_FACTORS)
def test_readout_respects_question_polarity_and_permuted_options(state):
    camera, obj = STATE_FACTORS[state]
    assert qa_answer(state, {"type": "camera"}) == ("yes" if camera else "no")
    assert qa_answer(state, {"type": "object", "ask_moving": False}) == (
        "no" if obj else "yes"
    )
    options = dict(zip("DCBA", STATE_FACTORS))
    answer = qa_answer(state, {"type": "joint", "options": options})
    assert options[answer] == state
    assert qa_answer(None, {"type": "camera"}) is None


def test_recorded_replacement_sampler_resumes_and_rejects_different_order():
    rows = [SampleRef("a", "neither", "ADT"), SampleRef("b", "both", "AV2")]
    sampler = PlannedEpochSampler(rows, ["a", "a", "b"])
    assert sampler.next_index() == 0
    restored = PlannedEpochSampler(rows, ["a", "a", "b"])
    restored.load_state_dict(sampler.state_dict())
    assert [restored.next_index(), restored.next_index()] == [0, 1]
    with pytest.raises(SamplerContractError):
        PlannedEpochSampler(rows, ["a", "b", "b"]).load_state_dict(sampler.state_dict())


def test_loader_never_encodes_reference_answer_or_state(tmp_path):
    np.savez(tmp_path / "rgb.npz", rgb=np.zeros((20, 16, 16, 3), dtype=np.uint8))
    row = {
        "case_id": "a",
        "source": "fixture",
        "rgb_path": "rgb.npz",
        "timestamps_ns": list(range(20)),
        "boxes_xyxy": [[1, 1, 8, 8]] * 20,
        "state": "both",
        "answer": "SECRET_REFERENCE",
        "historical_exposure": "SECRET_METADATA",
    }
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    request = MotionDataset(manifest).request(0)
    assert "SECRET" not in request.prompt
    assert not hasattr(request, "state")
    assert not hasattr(request, "answer")


def test_evaluator_keeps_parse_failures_in_denominator(tmp_path):
    class Dataset:
        rows = [
            dict(
                case_id=str(i),
                source="ADT",
                state="both",
                question={"type": "camera"},
                answer="yes",
            )
            for i in range(2)
        ]

        def __len__(self):
            return 2

        def request(self, index):
            return index

    class Backend:
        def generate(self, request, **kwargs):
            return SimpleNamespace(
                text=canonical_answer("both") if request == 0 else "invalid"
            )

    evaluate(Dataset(), Backend(), tmp_path, {})
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["overall"] == {"n": 2, "correct": 1, "accuracy": 50.0}
    assert metrics["parse_failures"] == 1


@pytest.mark.parametrize("stage", ["G", "R"])
def test_language_update_logs_total_loss_and_preserves_gradient(monkeypatch, stage):
    import torch
    from mosder.train import engine

    values = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
    spans = {
        name: (i, i + 1)
        for i, name in enumerate(("camera", "object", "state", "description"))
    }
    monkeypatch.setattr(
        engine, "plan_canonical_language", lambda *a: SimpleNamespace(spans=spans)
    )
    monkeypatch.setattr(engine, "validate_score_against_plan", lambda *a: None)
    adapter = object.__new__(engine.MoSDeRExecutionAdapter)
    adapter.backend = SimpleNamespace(
        teacher_forced_loss=lambda *a, **k: SimpleNamespace(
            token_log_probabilities=values
        )
    )
    example = engine.TrainingExample("fixture", "both", "fixture", None)
    record = adapter.backward_one(SimpleNamespace(stage=stage), example)
    assert record["total"] == 2.5
    torch.testing.assert_close(values.grad, torch.full((4,), -0.25))


def test_downstream_update_explicitly_uses_full_route(monkeypatch):
    import torch
    from contextlib import nullcontext
    from mosder.downstream import training
    from mosder.models.routing import FactorRoute

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    model = torch.nn.Module()
    model.register_parameter("adapter", parameter)
    calls = []

    def score(request, answer, *, route):
        assert route == FactorRoute.FULL_LANGUAGE
        calls.append(request)
        return SimpleNamespace(token_log_probabilities=-parameter.square().expand(2))

    backend = SimpleNamespace(model=model, teacher_forced_loss=score)
    monkeypatch.setattr(
        training,
        "source_rehearsal_request",
        lambda backend, request: nullcontext(request),
    )
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    result = training.qa_rehearsal_step(
        backend,
        optimizer,
        [("adapter", parameter)],
        [("qa", "yes")] * 8,
        [("source", "neither")] * 2,
    )
    assert calls.count("qa") == 8 and calls.count("source") == 2
    assert result["qa_loss"] == result["source_loss"] == 1.0
    assert parameter.item() < 1.0
