"""Check Warpspeed schedule boundaries with the packaged libraries and no scene data.

These cases exercise the real scheduler. A stand-in for the large GPU model
records its inputs, so an unexpected step or missing cap is easy to locate.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


def setUpModule():
    """Keep CuPy's runtime directory and any temporary files inside this test."""
    import studio_config

    scratch = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(scratch.cleanup)
    local = patch.object(studio_config, "BASE", Path(scratch.name))
    local.start()
    unittest.addModuleCleanup(local.stop)

    # The trainer imports CuPy after reading BASE. Restore process-wide paths
    # when a test harness imports this file alongside the other QA modules.
    environment = patch.dict("os.environ", {})
    environment.start()
    unittest.addModuleCleanup(environment.stop)


def fake_learner(view_count=471):
    from warpspeed.strategy import Learner

    learner = Learner.__new__(Learner)
    learner.model = SimpleNamespace(
        count=1000, split_stats=np.ones((4, 4)), grow=Mock(side_effect=lambda count: count)
    )
    from functools import partial

    from warpspeed.engine import Model

    # This fixture tests scheduling. Use the real canonical export method.
    learner.protect_surfaces = False
    learner.model.atlas = None
    learner.model.verify_updates = Mock()
    learner.model.restore_order = Mock()
    learner.model.export_rows = partial(Model.export_rows, learner.model)
    learner.training_limit = 1500
    learner.cameras = range(view_count)
    learner.reuse_start = None
    learner.setup = {"landmarks": 750}
    learner.log = {"reuse": [], "completion": {"count": 0}}
    learner.allocation = None
    learner.retirement = learner.integrity = None
    learner.coverage_weight = 0.012
    learner.first_full = learner.last_growth = None
    learner.model.capacity = 1500
    return learner


class ScheduleTests(unittest.TestCase):
    def test_each_epoch_uses_every_camera(self):
        from warpspeed.train import order_for

        order = order_for(13, 31)
        np.testing.assert_array_equal(order, order_for(13, 31))
        for start in (0, 13):
            np.testing.assert_array_equal(np.sort(order[start : start + 13]), np.arange(13))
        self.assertEqual(len(np.unique(order[26:])), 5)

    def test_split_cadence_and_remaining_capacity(self):
        learner = fake_learner()
        due = [step for step in range(1, 6001) if learner._grow_if_due(step)]
        self.assertEqual(due, list(range(125, 1251, 125)))
        self.assertEqual(learner.model.grow.call_args.args, (205,))
        learner.training_limit = 1007
        self.assertEqual(learner._grow_if_due(125), 7)
        learner.training_limit = 1000
        self.assertEqual(learner._grow_if_due(125), 0)

    def test_reuse_starts_only_after_a_full_observation_window(self):
        learner = fake_learner()
        with patch("warpspeed.strategy.migrate", return_value=12) as migrate:
            learner._reuse_if_due(471)
            self.assertIsNone(learner.reuse_start)
            learner.model.count = learner.training_limit
            learner._reuse_if_due(501)
            self.assertEqual(learner.reuse_start, 942)
            self.assertTrue(learner.model.split_stats.all())
            for step in range(502, 6001):
                learner._reuse_if_due(step)
            self.assertFalse(learner.model.split_stats.any())
            self.assertEqual(learner.log["reuse"], [[s, 12] for s in range(1413, 4301, 471)])
            self.assertEqual(
                migrate.call_args.kwargs,
                {"threshold": 3.0, "protect": False, "learner": learner, "step": 4239},
            )

    def test_small_scan_reuse_has_minimum_interval(self):
        learner = fake_learner(view_count=20)
        learner.model.count = learner.training_limit
        with patch("warpspeed.strategy.migrate", return_value=4):
            for step in range(1, 921):
                learner._reuse_if_due(step)
        self.assertEqual(learner.log["reuse"], [[470, 4], [920, 4]])

    def test_short_and_long_runs_share_the_same_annealing(self):
        learner = fake_learner()
        learner.model.step = Mock()
        learner.parameters = {}
        learner.images = learner.depths = range(471)
        for step, total, expected in [
            (1, 500, 1.0),
            (500, 500, None),
            (500, 6000, None),
            (1501, 6000, 0.28),
            (6000, 6000, 0.28),
        ]:
            learner.update(step, 4, total)
            anneal = learner.model.step.call_args.kwargs["anneal"]
            self.assertAlmostEqual(anneal, expected if expected else 1 - 0.72 * 499 / 1500)

    def test_export_only_color_pass_leaves_training_coefficients_intact(self):
        class DeviceArray(np.ndarray):
            def get(self):
                return np.asarray(self)

        learner = fake_learner()
        learner.model.count = 2
        learner.model.points = np.zeros((2, 12)).view(DeviceArray)
        learner.model.sh = np.ones((48, 2)).view(DeviceArray)
        learner.log["completion"] = {"count": 0}
        learner.layer = None
        learner.images = []
        with (
            patch("warpspeed.radiance.correction", return_value=(np.ones((48, 2)), {})) as color,
            patch("warpspeed.strategy.export_cloud") as save,
        ):
            learner.publish(Path("unused.ply"), 3999)
            color.assert_not_called()
            learner.publish(Path("unused.ply"), 4000)
            color.assert_called_once()
            saved = save.call_args.args[0]
            np.testing.assert_allclose(saved.sh, 1.85)
            np.testing.assert_array_equal(learner.model.sh, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
