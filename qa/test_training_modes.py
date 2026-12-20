"""Offscreen Qt tests for editing an exact count and an independent Auto ceiling."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from fit_options import (
    AUTO_TRAIN,
    BRUSH_ENGINE,
    DEFAULT_AUTO_LIMIT,
    MAX_STEPS,
    WARPSPEED,
    auto_train,
)
from setup_panel import SetupPanel
from ui import theme


def setUpModule():
    global app
    app = QApplication.instance() or QApplication([])
    theme(app)


class TrainingControls(unittest.TestCase):
    def setUp(self):
        panel = self.panel = SetupPanel()
        panel.setAttribute(Qt.WA_DontShowOnScreen)
        panel.resize(350, 1100)
        panel.show()
        app.processEvents()
        self.addCleanup(panel.close)

    def test_default_and_old_presets(self):
        panel = self.panel
        self.assertEqual(panel.profile.currentText(), "Balanced")
        self.assertEqual(panel.steps.value(), 6000)
        self.assertTrue(panel.saveMode.currentData())
        for name, n in (("Preview", 1000), ("Fast", 4000), ("Balanced", 6000)):
            panel.profile.setCurrentText(name)
            self.assertEqual(panel.steps.value(), n)
            self.assertEqual(panel.steps.accessibleName(), "Steps")
            self.assertEqual(panel.cap.value(), 600000)

    def test_custom_exact_editor(self):
        panel = self.panel
        for steps in (18391, 250, 1, 6001, 30000, 100001, MAX_STEPS):
            # Use edit/commit as well as programmatic setValue so a typed
            # integer cannot be truncated or rounded to the spinner increment.
            panel.steps.lineEdit().setText(str(steps))
            panel.steps.interpretText()
            self.assertEqual(panel.steps.value(), steps)
            self.assertEqual(panel.profile.currentText(), "Custom")
        self.assertEqual(panel.steps.maximum(), MAX_STEPS)

    def test_edit_in_auto_mode_keeps_the_mode(self):
        panel = self.panel
        panel.profile.setCurrentText(AUTO_TRAIN)
        self.assertEqual(panel.steps.value(), DEFAULT_AUTO_LIMIT)
        self.assertEqual(panel.steps.accessibleName(), "Max steps")
        panel.steps.setValue(45231)
        panel.cap.setValue(740000)
        panel.interval.setValue(1553)
        panel.saveMode.setCurrentIndex(1)
        self.assertEqual(panel.profile.currentText(), AUTO_TRAIN)
        self.assertTrue(panel.intervalRow.isVisible())
        self.assertEqual(panel.steps.value(), 45231)
        panel.profile.setCurrentText("Custom")
        self.assertEqual(panel.steps.accessibleName(), "Steps")
        self.assertEqual(panel.steps.value(), 6000)
        panel.steps.setValue(40007)
        panel.cap.setValue(830000)
        panel.profile.setCurrentText(AUTO_TRAIN)
        self.assertEqual(
            (panel.steps.value(), panel.cap.value(), panel.interval.value()), (45231, 740000, 1553)
        )
        panel.profile.setCurrentText("Custom")
        self.assertEqual((panel.steps.value(), panel.cap.value()), (40007, 830000))

    def test_brush_switch_does_not_change_warpspeed_or_offer_auto(self):
        panel = self.panel
        panel.profile.setCurrentText(AUTO_TRAIN)
        panel.steps.setValue(102003)
        panel.trainer.setCurrentIndex(panel.trainer.findData(BRUSH_ENGINE))
        self.assertEqual(panel.profile.findText(AUTO_TRAIN), -1)
        self.assertEqual(panel.steps.maximum(), 100000)
        panel.steps.setValue(12101)
        panel.trainer.setCurrentIndex(panel.trainer.findData(WARPSPEED))
        self.assertEqual(panel.profile.currentText(), AUTO_TRAIN)
        self.assertEqual(panel.steps.value(), 102003)
        panel.trainer.setCurrentIndex(panel.trainer.findData(BRUSH_ENGINE))
        self.assertEqual(panel.steps.value(), 12101)

    def test_serialization_and_short_run_warning(self):
        panel = self.panel
        panel.source = SimpleNamespace(
            kind="reuse",
            paths=range(201),
            meta={"height": 360, "width": 640, "points": 900, "project": "example.warp"},
            name="Synthetic",
        )
        panel.profile.setCurrentText(AUTO_TRAIN)
        panel.steps.setValue(13321)
        job = panel.job()
        self.assertTrue(auto_train(job))
        self.assertEqual(job["steps"], 13321)
        panel.profile.setCurrentText("Custom")
        panel.steps.setValue(57)
        job = panel.job()
        self.assertEqual(job["steps"], 57)
        self.assertFalse(auto_train(job))
        self.assertIn("pass", panel.trainingNote.text())
        panel.steps.setValue(31234)
        self.assertEqual(panel.job()["steps"], 31234)
        self.assertNotIn("Shorter", panel.trainingNote.text())

    def test_auto_splat_is_independent_and_brush_safe(self):
        panel = self.panel
        panel.source = SimpleNamespace(
            kind="reuse",
            paths=range(201),
            meta={"height": 360, "width": 640, "points": 900, "project": "example.warp"},
            name="Synthetic",
        )
        self.assertTrue(panel.job()["auto_splat"])
        self.assertEqual(panel.job()["surface_recovery"], "bounded")
        self.assertTrue(panel.job()["protect_surfaces"])
        self.assertEqual(panel.job()["spatial_mode"], "auto")
        self.assertEqual(panel.cap.maximum(), 5_500_000)
        panel.autoSplat.click()
        self.assertNotIn("auto_splat", panel.job())
        self.assertNotIn("surface_recovery", panel.job())
        self.assertFalse(panel.recovery.isEnabled())
        self.assertFalse(panel.protectSurfaces.isEnabled())
        self.assertFalse(panel.spatial.isEnabled())
        self.assertNotIn("protect_surfaces", panel.job())
        self.assertNotIn("spatial_mode", panel.job())
        self.assertEqual(panel.cap.maximum(), 2_000_000)
        panel.autoSplat.click()
        self.assertTrue(panel.job()["auto_splat"])
        self.assertEqual(panel.profile.currentText(), "Balanced")
        panel.profile.setCurrentText(AUTO_TRAIN)
        panel.cap.lineEdit().setText("2000000")
        job = panel.job()
        self.assertEqual(job["cap"], 2_000_000)
        self.assertTrue(auto_train(job) and job["auto_splat"])
        panel.trainer.setCurrentIndex(panel.trainer.findData(BRUSH_ENGINE))
        self.assertTrue(panel.autoSplatRow.isHidden())
        self.assertTrue(panel.recoveryRow.isHidden())
        self.assertTrue(panel.spatialRow.isHidden())
        self.assertTrue(panel.protectionRow.isHidden())
        self.assertNotIn("surface_recovery", panel.job())
        self.assertNotIn("auto_splat", panel.job())
        panel.trainer.setCurrentIndex(panel.trainer.findData(WARPSPEED))
        self.assertTrue(panel.job()["auto_splat"])
        panel.profile.setCurrentText("Preview")
        self.assertIn("Standard growth", panel.trainingNote.text())
        panel.profile.setCurrentText("Custom")
        panel.steps.setValue(6123)
        self.assertEqual(panel.job()["steps"], 6123)
        panel.autoSplat.click()
        self.assertNotIn("auto_splat", panel.job())
        self.assertEqual(panel.job()["steps"], 6123)

    def test_recovery_setting_survives_engine_and_save_mode_switches(self):
        p = self.panel
        p.source = SimpleNamespace(
            kind="reuse",
            paths=range(201),
            name="Synthetic",
            meta={"height": 360, "width": 640, "points": 900, "project": "example.warp"},
        )
        for mode in ("original", "off", "bounded"):
            p.recovery.setCurrentIndex(p.recovery.findData(mode))
            p.saveMode.setCurrentIndex(1)
            p.trainer.setCurrentIndex(p.trainer.findData(BRUSH_ENGINE))
            self.assertNotIn("surface_recovery", p.job())
            p.trainer.setCurrentIndex(p.trainer.findData(WARPSPEED))
            p.saveMode.setCurrentIndex(0)
            self.assertEqual(p.job()["surface_recovery"], mode)
            p.autoSplat.click()
            self.assertNotIn("surface_recovery", p.job())
            p.autoSplat.click()
            self.assertEqual(p.job()["surface_recovery"], mode)

    def test_preferences_round_trip_in_a_private_home(self):
        import window

        def check(auto, mode, select=None):
            studio = window.Studio()
            studio.setAttribute(Qt.WA_DontShowOnScreen)
            try:
                p = studio.setup
                self.assertEqual(p.recovery.currentData(), mode)
                self.assertEqual(p.autoSplat.isChecked(), auto)
                if select:
                    p.recovery.setCurrentIndex(p.recovery.findData(select))
                    p.autoSplat.click()
                studio.write_settings()
            finally:
                studio.close()
                studio.deleteLater()
                app.processEvents()

        # Patch the settings path before constructing a normal window. This
        # checks the production read/write path without using the user's files.
        with tempfile.TemporaryDirectory() as td:
            prefs = Path(td) / "preferences.json"
            with patch.object(window, "PREFS", prefs):
                check(True, "bounded", "original")
                check(False, "original", "off")
                check(True, "off")
                prefs.write_text(json.dumps(dict(auto_splat=False)), encoding="utf-8")
                check(False, "bounded")
                prefs.write_text(json.dumps(dict(surface_recovery="invalid")), encoding="utf-8")
                check(True, "bounded")

    def test_colmap_signature_and_auto_splat_coexist(self):
        panel = self.panel
        panel.source = SimpleNamespace(
            kind="colmap",
            paths=range(72),
            name="Test",
            size=lambda *args: (1152, 1152),
            meta={
                "model": "sparse",
                "photo_root": "photos",
                "signature": "manifest",
                "has_points": True,
                "has_observations": True,
            },
        )
        panel.frames.setValue(72)
        panel.autoSplat.setChecked(True)
        job = panel.job()
        self.assertEqual(job["colmap_signature"], "manifest")
        self.assertEqual(job["seed_limit"], 600000)
        self.assertTrue(job["auto_splat"])
        self.assertFalse(job["rebuild_seed"])
        panel.autoSplat.setChecked(False)
        self.assertNotIn("auto_splat", panel.job())

    def test_pending_edits_are_committed_by_generate(self):
        panel = self.panel
        panel.source = SimpleNamespace(
            kind="reuse",
            paths=range(431),
            meta={"height": 720, "width": 1280, "points": 200, "project": "exercise.warp"},
            name="Exercise",
        )
        panel.steps.lineEdit().setText("24713")
        job = panel.job()
        self.assertEqual((job["profile"], job["steps"]), ("Custom", 24713))
        panel.profile.setCurrentText(AUTO_TRAIN)
        panel.steps.lineEdit().setText("21453")
        job = panel.job()
        self.assertTrue(auto_train(job))
        self.assertEqual(job["steps"], 21453)
        panel.steps.lineEdit().clear()
        with self.assertRaises(ValueError):
            panel.job()

    def test_final_only_and_arbitrary_save_boundary(self):
        panel = self.panel
        panel.steps.setValue(11013)
        panel.interval.setValue(1001)
        panel.keep.setChecked(True)
        self.assertTrue(panel.intervalRow.isHidden())
        panel.saveMode.setCurrentIndex(1)
        self.assertIn("12 saved", panel.budget.text())
        panel.keep.setChecked(False)
        self.assertIn("2 saved", panel.budget.text())
        panel.saveMode.setCurrentIndex(0)
        self.assertIn("1 saved", panel.budget.text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
