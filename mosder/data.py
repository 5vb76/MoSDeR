"""Portable, predecoded RGB inputs. Labels never enter the inference request."""

import json
from pathlib import Path
import numpy as np
from mosder.backbones.native import RGB20Request
from mosder.train.engine import TrainingExample
from mosder.train.sampler import SampleRef

SOURCE_PROMPT = (
    "Analyze the motion source in this 20-frame video for the queried target "
    "specified by the oracle box track. Distinguish camera motion from "
    "target-object motion. Respond using exactly four lines: Camera, Object, "
    "State, Description."
)


class MotionDataset:
    def __init__(self, manifest, data_root=None):
        self.path = Path(manifest)
        self.root = Path(data_root) if data_root else self.path.parent
        self.rows = [
            json.loads(line)
            for line in self.path.read_text().splitlines()
            if line.strip()
        ]
        ids = [r["case_id"] for r in self.rows]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("manifest must contain nonempty, unique case IDs")

    def __len__(self):
        return len(self.rows)

    @property
    def refs(self):
        return tuple(
            SampleRef(r["case_id"], r["state"], r["source"]) for r in self.rows
        )

    def request(self, index):
        row = self.rows[index]
        with np.load(self.root / row["rgb_path"], allow_pickle=False) as payload:
            rgb = payload["rgb"]
        request = RGB20Request(
            frames=rgb,
            timestamps_ns=row["timestamps_ns"],
            oracle_boxes_xyxy=row["boxes_xyxy"],
            prompt=SOURCE_PROMPT,
            request_id=row["case_id"],
        )
        request.validated()
        return request

    def __getitem__(self, index):
        row = self.rows[index]
        return TrainingExample(
            row["case_id"], row["state"], row["source"], self.request(index)
        )
