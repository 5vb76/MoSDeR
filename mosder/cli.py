"""Training and evaluation entry points for MoSDeR training and mixed-QA evaluation."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import torch

from mosder.data import MotionDataset
from mosder.models.family_backend import load_local_mosder_backend
from mosder.models.language import parse_four_line_language, LanguagePlanContractError
from mosder.train.checkpoint import (
    set_global_seed,
    method_parameter_state,
    load_method_parameter_state,
    capture_rng_state,
    restore_rng_state,
    configure_reproducible_numeric_environment,
)
from mosder.train.engine import (
    MoSDeRExecutionAdapter,
    all_method_parameters,
    run_current_epoch,
)
from mosder.train.protocol import RunProtocol, canonical_sha256
from mosder.train.sampler import PlannedEpochSampler
from mosder.evaluation import qa_answer, summarize


def save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def read_weights(backend, path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("method_parameter_state", payload)
    load_method_parameter_state(all_method_parameters(backend), state)
    return payload


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        q = sub.add_parser(command)
        q.add_argument("--config", required=True)
        q.add_argument("--manifest", required=True)
        q.add_argument("--data-root")
        q.add_argument("--output", required=True)
        q.add_argument("--device", default="cuda:0")
        q.add_argument("--checkpoint", required=command == "evaluate")
        if command == "train":
            q.add_argument("--resume", action="store_true")
            q.add_argument(
                "--stop-after-updates",
                type=int,
                help="Save and stop at this global update boundary",
            )
    return p


def main():
    args = parser().parse_args()
    if (
        getattr(args, "stop_after_updates", None) is not None
        and args.stop_after_updates < 1
    ):
        raise ValueError("--stop-after-updates must be positive")
    cfg = json.loads(Path(args.config).read_text())
    dataset = MotionDataset(args.manifest, args.data_root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.command == "train" and (output / "latest.pt").exists() and not args.resume:
        raise ValueError(
            "output already contains a training run; use --resume or a new output"
        )
    if args.command == "evaluate" and (output / "predictions.jsonl").exists():
        raise ValueError("predictions already exist; choose a new output directory")
    configure_reproducible_numeric_environment()
    set_global_seed(cfg["seed"])
    backend = load_local_mosder_backend(
        cfg["family"],
        device=args.device,
        dtype=cfg.get("dtype"),
        **cfg.get("backend_options", {}),
    )
    try:
        if args.command == "train":
            try:
                train(args, cfg, dataset, backend, output)
            except TrainingPaused:
                print(
                    "Saved at the requested update boundary. Resume with --resume.",
                    flush=True,
                )
        else:
            read_weights(backend, args.checkpoint)
            backend.configure_mosder_stage("FROZEN")
            evaluate(dataset, backend, output, cfg)
    finally:
        backend.close()


class TrainingPaused(Exception):
    """Training stopped at a fully saved optimizer boundary."""


def train(args, cfg, dataset, backend, output):
    adapter = MoSDeRExecutionAdapter(backend)
    order_path = Path(args.config).resolve().parent / cfg["training_order"]
    orders = json.loads(order_path.read_text())
    identity = canonical_sha256({"config": cfg, "rows": dataset.rows, "orders": orders})
    payload = None
    if args.resume:
        payload = read_weights(backend, output / "latest.pt")
        if payload["run_identity"] != identity:
            raise ValueError("resume config/data membership differs from checkpoint")
    elif args.checkpoint:
        read_weights(backend, args.checkpoint)
    (output / "config.json").write_text(json.dumps(cfg, indent=2))
    stages = cfg["stages"]
    global_step = 0
    for stage in stages:
        if payload and stages.index(stage) < stages.index(payload["stage"]):
            continue
        epochs = cfg["epochs_per_stage"]
        accumulation = cfg["accumulation"]
        if epochs != 1:
            raise ValueError("recorded MoSA recipe uses one 5000-draw epoch per stage")
        sampler = PlannedEpochSampler(dataset.refs, orders[stage])
        total = math.ceil(len(sampler.order) / accumulation)
        runtime = adapter.configure_stage(
            stage,
            total_optimizer_steps=total,
            protocol=RunProtocol(),
            global_optimizer_step=global_step,
        )
        if payload:
            sampler.load_state_dict(payload["sampler"])
            runtime.optimizer.load_state_dict(payload["optimizer"])
            runtime.scheduler.load_state_dict(payload["scheduler"])
            runtime.stage_optimizer_step = payload["step"]
            runtime.global_optimizer_step = payload["global_step"]
            runtime.micro_examples_seen = payload["examples_seen"]
            restore_rng_state(payload["rng"])
            if sampler.at_epoch_end:
                sampler.finish_epoch()
            payload = None
        started = time.monotonic()
        initial_step = runtime.stage_optimizer_step

        def boundary(runtime, sampler, boundary):
            elapsed = time.monotonic() - started
            remaining = total - runtime.stage_optimizer_step
            eta = (
                remaining
                * elapsed
                / max(1, runtime.stage_optimizer_step - initial_step)
            )
            record = asdict(boundary)
            record.update(elapsed_seconds=elapsed, eta_seconds=eta)
            with (output / "training.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(
                f"{stage} {runtime.stage_optimizer_step}/{total} loss={record['loss_means']['total']:.4f} ETA={eta / 60:.1f}min",
                flush=True,
            )
            if (
                runtime.stage_optimizer_step % cfg["save_every"] == 0
                or (
                    args.stop_after_updates is not None
                    and runtime.global_optimizer_step >= args.stop_after_updates
                )
                or runtime.stage_optimizer_step == total
            ):
                save(
                    output / "latest.pt",
                    {
                        "method_parameter_state": method_parameter_state(
                            adapter.method_parameters
                        ),
                        "run_identity": identity,
                        "stage": stage,
                        "step": runtime.stage_optimizer_step,
                        "global_step": runtime.global_optimizer_step,
                        "examples_seen": runtime.micro_examples_seen,
                        "sampler": sampler.state_dict(),
                        "optimizer": runtime.optimizer.state_dict(),
                        "scheduler": runtime.scheduler.state_dict(),
                        "rng": capture_rng_state(),
                    },
                )

            if (
                args.stop_after_updates is not None
                and runtime.global_optimizer_step >= args.stop_after_updates
            ):
                raise TrainingPaused

        while not sampler.exhausted:
            run_current_epoch(
                adapter,
                runtime,
                sampler,
                dataset,
                accumulation=accumulation,
                gradient_clip_max_norm=1.0,
                on_optimizer_boundary=boundary,
            )
        save(
            output / f"{stage}.pt",
            {
                "method_parameter_state": method_parameter_state(
                    adapter.method_parameters
                ),
                "family": cfg["family"],
                "stage": stage,
            },
        )
        global_step = runtime.global_optimizer_step


@torch.no_grad()
def evaluate(dataset, backend, output, cfg):
    records = []
    started = time.monotonic()
    for index, row in enumerate(dataset.rows):
        result = backend.generate(
            dataset.request(index), max_new_tokens=cfg.get("max_new_tokens", 128)
        )
        text = result.text
        try:
            state = parse_four_line_language(text.strip()).state
        except LanguagePlanContractError:
            state = None
        # Ground truth is used only after generation and deterministic readout.
        answer = qa_answer(state, row["question"])
        record = {
            "case_id": row["case_id"],
            "source": row["source"],
            "state": row["state"],
            "question_type": row["question"]["type"],
            "text": text,
            "predicted_state": state,
            "answer": answer,
            "correct": answer == row["answer"],
        }
        records.append(record)
        with (output / "predictions.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if (index + 1) % 10 == 0 or index + 1 == len(dataset):
            score = summarize(records)
            (output / "metrics.json").write_text(json.dumps(score, indent=2))
            elapsed = time.monotonic() - started
            print(
                f"{index + 1}/{len(dataset)} accuracy={score['overall']['accuracy']:.2f}% ETA={elapsed / (index + 1) * (len(dataset) - index - 1) / 60:.1f}min",
                flush=True,
            )


if __name__ == "__main__":
    main()
