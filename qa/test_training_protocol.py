"""Drive the real worker parser with local checkpoint files and a simulated trainer stream."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from worker import Reconstruction

from auto_train import Monitor
from fit_options import AUTO_TRAIN, WARPSPEED
from splat_io import export_cloud
from studio_config import json_read, json_write
from warpspeed.data import ascloud


def result(step, reason=None):
    return dict(kind="checkpoint", step=step, stop_reason=reason, count=4, learned=4, estimated=0)


def plateau():
    monitor = Monitor(12, 30000)
    reports = []
    for step in range(500, 30000, 500):
        rows = [dict(view=i, n=120, psnr=28.0, edge=0.01, low=0.03) for i in range(12)]
        state = monitor.observe(step, rows)
        reports.append(
            dict(kind="assessment", step=step, summary=state, samples=rows, seconds=0.02)
        )
        if state["stop"]:
            break
    return reports


class WorkerProtocol(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.job = dict(
            name="Spot check",
            kind="reuse",
            mode="reuse",
            created="2026-01-01",
            trainer=WARPSPEED,
            steps=30000,
            profile=AUTO_TRAIN,
            degree=3,
            cap=600000,
            interval=500,
            final_only=True,
            keep_all=False,
        )
        render = np.zeros((4, 12), "f")
        render[:, 2] = 1.0
        render[:, 4:7] = -3.0
        render[:, 8] = 1.0
        self.cloud = ascloud(render, np.zeros((48, 4), "f"))

    def simulate(self, records, *, manual=False, truncate=False):
        json_write(self.folder / "job.json", self.job)
        worker = Reconstruction(self.folder)
        worker.scene.update(views=12, shape=[360, 640], points=32)
        if manual:
            (worker.root / "finish.request").touch()

        def process(tag, command, watch):
            path = worker.logs / "warpspeed.log"
            with path.open("wb") as stream:
                for entry in records:
                    if entry["kind"] == "checkpoint":
                        name = worker.fit / f"step_{entry['step']:04d}.ply"
                        if not name.exists():
                            export_cloud(self.cloud, name)
                        if truncate:
                            name.write_bytes(name.read_bytes()[:-1])
                    # The child can flush a JSON record in multiple writes.
                    stream.write(b"WARPSPEED ")
                    stream.flush()
                    watch(path)
                    stream.write(json.dumps(entry).encode("utf8") + b"\n")
                    stream.flush()
                    watch(path)

        with patch.object(worker, "process", process), contextlib.redirect_stdout(io.StringIO()):
            worker.train_warpspeed()
        return json_read(worker.project)

    def test_confirmed_plateau_can_save_between_checkpoints(self):
        reports = plateau()
        self.job.update(final_only=False, interval=8011)
        info = self.simulate([*reports, result(reports[-1]["step"], "plateau")])
        self.assertEqual(info["status"], "complete")
        self.assertTrue(info["automatic"])
        self.assertFalse(info["early"])
        self.assertEqual(info["requested"], 30000)
        self.assertEqual(info["step"], reports[-1]["step"])
        self.assertEqual(info["last_check"], reports[-1]["summary"])
        lines = (self.folder / "logs/auto-train.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), len(reports))

    def test_auto_cannot_finish_without_measurements(self):
        with self.assertRaisesRegex(ValueError, "verified stop"):
            self.simulate([result(5000, "plateau")])

    def test_altered_measurement_decision_rejected(self):
        line = plateau()[0]
        line["summary"]["stop"] = True
        with self.assertRaisesRegex(ValueError, "measurements"):
            self.simulate([line])

    def test_custom_rejects_automatic_exit(self):
        self.job.update(profile="Custom")
        with self.assertRaisesRegex(ValueError, "verified stop"):
            self.simulate([result(6000, "plateau")])

    def test_no_final_claim_without_reason(self):
        self.job.update(profile="Custom", final_only=False)
        with self.assertRaisesRegex(RuntimeError, "expected PLY"):
            self.simulate([result(500)])

    def test_finish_requires_operator_signal(self):
        with self.assertRaisesRegex(ValueError, "verified stop"):
            self.simulate([result(525, "manual")])

    def test_user_finish_is_recorded_separately(self):
        info = self.simulate([result(525, "manual")], manual=True)
        self.assertTrue(info["early"])
        self.assertEqual(info["stop_reason"], "manual")

    def test_non_round_step_and_two_file_retention(self):
        self.job.update(profile="Custom", steps=10237, interval=3101, final_only=False)
        info = self.simulate([result(3101), result(6202), result(9303), result(10237, "steps")])
        self.assertEqual(info["step"], 10237)
        self.assertEqual(
            {p.name for p in (self.folder / "models").glob("*.ply")},
            {"step_9303.ply", "step_10237.ply"},
        )

    def test_splat_allocation_is_bound_to_the_requested_mode(self):
        self.job.update(auto_splat=True, profile="Custom")
        with self.assertRaisesRegex(ValueError, "allocation"):
            self.simulate([result(30000, "steps")])

    def test_valid_splat_report_is_retained(self):
        self.job.update(auto_splat=True, profile="Custom")
        allocation = dict(
            mode="coverage", reserved=800, last_growth=1250, first_full=None, recycled=0, skipped=0
        )
        info = self.simulate([result(30000, "steps") | dict(allocation=allocation)])
        self.assertEqual(info["allocation"], allocation)
        self.assertTrue(info["auto_splat"])

    def test_recovery_record_required_when_selected(self):
        self.job.update(auto_splat=True, surface_recovery="bounded", profile="Custom")
        allocation = dict(
            mode="coverage", reserved=800, last_growth=1250, first_full=None, recycled=0, skipped=0
        )
        record = result(30000, "steps") | dict(allocation=allocation)
        with self.assertRaisesRegex(ValueError, "recovery"):
            self.simulate([record])

    def test_recovery_abstention_is_published(self):
        self.job.update(auto_splat=True, surface_recovery="original", profile="Custom")
        surface = dict(
            mode="original",
            status="few_views",
            decision=0,
            proposed=0,
            removed=0,
            updates=0,
            depth_weight=None,
        )
        allocation = dict(
            mode="coverage",
            reserved=800,
            last_growth=1250,
            first_full=None,
            recycled=0,
            skipped=0,
            surface=surface,
        )
        info = self.simulate([result(30000, "steps") | dict(allocation=allocation)])
        self.assertEqual(info["allocation"]["surface"], surface)
        self.assertEqual(info["surface_recovery"], "original")

    def test_truncated_checkpoint_fails_even_at_ceiling(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.simulate([result(30000, "limit")], truncate=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
