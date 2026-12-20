"""Run the local automation contract with packaged Python, no GUI or training.

All files are private to TemporaryDirectory. Network services, actual media
reconstruction and installation profile changes are intentionally absent.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp_mcp
from PIL import Image

# The MCP wheel directory is intentionally absent from the desktop's search
# path. These imports must run after Warp's normal automation bootstrap.
# ruff: noqa: E402
DLL_DIRECTORY = warp_mcp.bootstrap()
from automation import policy
from automation.adapter import DESCRIPTIONS, server
from automation.channel import checked, signed
from automation.inputs import inventory, pin_files, recheck
from automation.models import SCHEMAS, Crop, Plan, Training
from automation.planning import training_settings
from automation.policy import (
    Problem,
    canonical,
    member,
    provision,
    read_profile,
    relative_name,
)
from automation.service import Service
from job_spec import build_job, video_views
from pydantic import ValidationError

from fit_options import WARPSPEED_PRESETS
from intake import stage_photos
from source import Source
from splat_io import Cloud, export_cloud, read_cloud


class Automation(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        change = patch.object(policy, "BASE", self.home)
        change.start()
        self.addCleanup(change.stop)
        self.profile_path = provision("test")
        self.p = read_profile("test")
        self.src = self.p.inputs["captures"]
        self.out = self.p.outputs["results"]
        self.model = self.src / "model.ply"
        self.xyz = np.column_stack((np.arange(100, dtype="f4"), np.zeros((100, 2), "f4")))
        cloud = Cloud(
            self.xyz,
            np.zeros((100, 3), "f4"),
            np.tile(np.array([1, 0, 0, 0], "f4"), (100, 1)),
            np.zeros(100, "f4"),
            np.zeros((100, 16, 3), "f4"),
            3,
            self.src / "initial.ply",
        )
        export_cloud(cloud, self.model)
        self.api = Service(self.p)
        self.db = self.api.ledger
        self.addCleanup(self.api.shutdown)

    def plan(self, **kw):
        return self.api.call(
            "warp_plan",
            dict(source=dict(kind="model", path="model.ply"), operation="convert", **kw),
        )

    def submit(self, plan, key="fixture"):
        return self.api.call(
            "warp_submit",
            dict(plan_id=plan["plan_id"], expected_digest=plan["digest"], idempotency_key=key),
        )

    def wait(self, jid):
        deadline = time.monotonic() + 15.0
        cursor = 0
        while time.monotonic() < deadline:
            status = self.db.status(jid, cursor, 200)
            if status["state"] in ("succeeded", "failed", "partial", "cancelled", "interrupted"):
                return status
            cursor = status["next_cursor"]
        self.fail("File delivery did not complete.")

    def test_windowless_import_and_registry(self):
        # A test runner may already have imported the desktop. Inspect a fresh
        # adapter process, just as an MCP client would start it.
        child = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys, warp_mcp; dll = warp_mcp.bootstrap(); "
                "from automation.adapter import server; app = server('test'); "
                "sys.exit(int(any(n.startswith('PySide6') for n in sys.modules)))",
            ],
            capture_output=True,
            timeout=45,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.assertEqual(child.returncode, 0, child.stderr.decode(errors="replace"))
        self.assertEqual(len(SCHEMAS), 9)
        self.assertEqual(set(SCHEMAS), set(DESCRIPTIONS))
        app = server("test")
        for tool in SCHEMAS:
            self.assertIs(app.get_tool_input_schema(tool)["additionalProperties"], False)

    def test_profile_is_separate_and_provision_is_exclusive(self):
        self.assertTrue(self.p.outputs["results"].is_relative_to(self.home))
        self.assertTrue(self.p.inputs["captures"].is_relative_to(self.home))
        self.assertFalse(self.out.is_relative_to(self.src))
        original = self.profile_path.read_bytes()
        with self.assertRaises(Problem):
            provision("test")
        self.assertEqual(original, self.profile_path.read_bytes())
        registration = json.loads((self.home / "Automation/Clients/test.json").read_text())
        self.assertEqual(registration["mcpServers"]["warp"]["args"], ["--mcp", "--profile", "test"])

    def test_paths(self):
        for value in [
            "",
            "../other",
            "a/../../b",
            "D:doc",
            "a:b",
            "//server/path",
            r"\device",
            "file. ",
            "C:/x",
            "con.txt",
            "aux",
            "a//x",
        ]:
            with self.subTest(value=value), self.assertRaises(Problem):
                relative_name(value)
        self.assertEqual(member(self.src, "model.ply"), self.model)
        with self.assertRaises(Problem):
            self.p.input("unknown", "model.ply")

    def test_no_overlapping_roots(self):
        config = json.loads(self.profile_path.read_text())
        config["outputs"]["results"] = str(self.src)
        self.profile_path.write_text(json.dumps(config))
        with self.assertRaises(Problem):
            read_profile("test")

    def test_invalid_inputs(self):
        for field, value in [
            ("views", True),
            ("views", 11),
            ("paths", []),
            ("long_edge_px", 10),
            ("unknown", 10),
            ("focal_px", float("nan")),
            ("end_seconds", "20"),
            ("component_id", "table"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValidationError):
                Plan.model_validate(dict(source={"kind": "video", "path": "a.mp4", field: value}))
        with self.assertRaises(ValidationError):
            Crop.model_validate(dict(shape="box", center=[0, 0, 0], size=[1, -1, 1]))

    def test_budget_and_engine(self):
        resolved = training_settings(self.p, Training())
        self.assertEqual(resolved["trainer"], "warpspeed")
        for key, value in WARPSPEED_PRESETS["Balanced"].items():
            self.assertEqual(value, resolved[key])
        for training in (
            Training(engine="brush"),
            Training(profile="Custom"),
            Training(steps=7),
            Training(profile="Custom", steps=70000),
            Training(auto_splat=False, spatial_mode="force"),
        ):
            with self.assertRaises(Problem):
                training_settings(self.p, training)

    def test_lens_identity_and_explicit_center(self):
        s = Source(
            "video",
            [self.src / "video.mp4"],
            {"width": 1920, "height": 1080, "duration": 30.1, "frames": 900},
            "Example",
            "Example",
            None,
        )
        t = training_settings(self.p, Training())
        opts = dict(mode="auto", side=1920, frames=video_views(s.meta), name="Example", training=t)
        job = build_job(s, **opts)
        self.assertIsNone(job["fx"])
        self.assertIsNone(job["pp"])
        self.assertEqual(job["frames"], 120)
        locked = build_job(s, **opts, principal=[960, 540], fov=90.0)
        self.assertEqual(locked["pp"], [960, 540])
        self.assertAlmostEqual(locked["fx"], 960)
        with self.assertRaises(ValueError):
            build_job(s, **opts, principal=[2000, 450])

    def test_explicit_photo_order(self):
        names = []
        for i in range(12):
            file = self.src / f"img{i}.png"
            Image.new("RGB", (320, 240), (10 * i, 31, 99)).save(file)
            names.append(file)
        ordered = names[::-1]
        result = stage_photos(ordered, self.out / "list", ordered=True)
        self.assertEqual([Path(r["path"]) for r in result["sources"]], ordered)
        result = stage_photos(ordered, self.out / "folder")
        self.assertEqual([Path(r["path"]) for r in result["sources"]], names)

    def test_stale_inputs_are_rejected_before_dispatch(self):
        p = self.plan()
        self.assertEqual(list(self.out.iterdir()), [])
        self.model.write_bytes(b"changed")
        with self.assertRaises(Problem) as caught:
            self.submit(p)
        self.assertEqual(caught.exception.code, "INPUT_CHANGED")
        self.assertIsNone(self.db.next_job())

    def test_pinned_files(self):
        source = inventory(self.p, self.src, [self.model])
        with pin_files(source):
            self.assertEqual(len(self.model.read_bytes()), source["bytes"])
            if os.name == "nt":
                with self.assertRaises(PermissionError):
                    self.model.write_bytes(b"denied")
        self.model.write_bytes(b"changed")
        with self.assertRaises(Problem):
            recheck(source)

    def test_profile_revocation(self):
        p = self.plan()
        data = json.loads(self.profile_path.read_text())
        data["permissions"].remove("convert")
        self.profile_path.write_text(json.dumps(data))
        with self.assertRaises(Problem):
            self.submit(p)
        other = Service(read_profile("test"))
        try:
            with self.assertRaises(Problem):
                other.ledger.get_plan(p["plan_id"], p["digest"])
        finally:
            other.shutdown()

    def test_no_data_export_without_permission(self):
        with self.assertRaises(Problem) as err:
            self.plan(delivery={"formats": ["dataset_zip"]})
        self.assertEqual(err.exception.code, "ACCESS_DENIED")

    def test_concurrent_lost_ack_and_expiry(self):
        p = self.plan()
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: self.submit(p), range(16)))
        self.assertEqual(len({q["job_id"] for q in results}), 1)
        self.assertEqual(sum(q["replayed"] for q in results), 15)
        with self.db.db:
            self.db.db.execute("DELETE FROM plans")
        self.assertTrue(self.submit(p)["replayed"])
        with self.assertRaises(Problem):
            self.submit(p, key="different")
        with self.assertRaises(Problem) as err:
            self.submit(self.plan(delivery={"formats": ["splat"]}))
        self.assertEqual(err.exception.code, "CONFLICT")

    def test_cancel_before_start_and_cursor(self):
        jid = self.submit(self.plan())["job_id"]
        self.assertEqual(self.db.status(jid)["queue_position"], 1)
        with self.assertRaises(Problem):
            self.api.call("warp_finish", {"job_id": jid})
        for _ in range(2):
            self.assertEqual(self.api.call("warp_cancel", {"job_id": jid})["state"], "cancelled")
        self.assertFalse(self.db.claim(jid))
        self.assertFalse(list(self.out.iterdir()))
        status = self.db.status(jid)
        self.assertFalse(self.db.status(jid, status["next_cursor"])["events"])

    def test_changed_runtime_state_and_job_pagination(self):
        p = self.plan()
        ids = [self.submit(p, "row" + str(i))["job_id"] for i in range(3)]
        first = self.api.call("warp_list_jobs", dict(limit=2))
        self.assertEqual([j["job_id"] for j in first["jobs"]], ids[:0:-1])
        second = self.api.call("warp_list_jobs", dict(cursor=first["next_cursor"]))
        self.assertEqual([j["job_id"] for j in second["jobs"]], ids[:1])
        self.assertTrue(self.db.claim(ids[0]))
        self.db.recover()
        self.assertEqual(self.db.get(ids[0])["state"], "interrupted")
        self.assertEqual(self.db.next_job(), ids[1])

    def test_event_paging(self):
        job = self.submit(self.plan())["job_id"]
        for i in range(67):
            self.api._event(
                job, dict(event="progress", value=i, total=100, stage="fit", trainer="warpspeed")
            )
        page = self.api.call("warp_status", {"job_id": job})
        self.assertEqual(len(page["events"]), 50)
        self.assertTrue(page["more_events"])
        rest = self.db.status(job, page["next_cursor"])
        self.assertFalse(rest["more_events"])
        self.assertGreater(rest["events"][0]["seq"], page["next_cursor"])
        self.assertTrue(rest["can_finish"])

    def test_immutable_filtered_conversion_and_tampered_file(self):
        initial = self.model.read_bytes()
        p = self.plan(
            filters=dict(volume=dict(shape="sphere", center=[50.0, 0.0, 0.0], diameter=20))
        )
        self.api.start()
        row = self.wait(self.submit(p)["job_id"])
        self.assertEqual(row["state"], "succeeded", row)
        artifact = row["artifacts"][0]
        out = self.out / artifact["path"]
        np.testing.assert_array_equal(read_cloud(out).centers, self.xyz[40:61])
        self.assertEqual(artifact["sha256"], hashlib.sha256(out.read_bytes()).hexdigest())
        self.assertEqual(self.model.read_bytes(), initial)
        out.write_bytes(b"changed")
        changed = self.api.call("warp_artifacts", dict(job_id=row["job_id"]))
        self.assertFalse(changed["artifacts"][0]["available"])
        with self.assertRaises(Problem):
            self.api.call(
                "warp_export",
                dict(
                    job_id=row["job_id"],
                    artifact_id="ply",
                    format="splat",
                    idempotency_key="changed",
                ),
            )

    def test_client_authentication_and_replay(self):
        key = os.urandom(32)
        nonce = os.urandom(32)
        expected = dict(status="ok")
        request = signed(key, nonce, canonical(expected).encode())
        self.assertEqual(checked(key, nonce, request), expected)
        for other in [request[:-1] + b"*", request[:20]]:
            with self.assertRaises(ValueError):
                checked(key, nonce, other)
        with self.assertRaises(ValueError):
            checked(key, os.urandom(32), request)


if __name__ == "__main__":
    unittest.main()
