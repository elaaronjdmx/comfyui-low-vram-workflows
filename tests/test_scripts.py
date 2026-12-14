"""Standard-library unit tests for scripts/ tooling and shipped workflows."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
WORKFLOWS_DIR = REPO_ROOT / "workflows"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import queue_workflow  # noqa: E402
import validate_workflow  # noqa: E402
import vram_cleanup  # noqa: E402


class TestValidateWorkflow(unittest.TestCase):
    def test_shipped_workflows_pass(self) -> None:
        workflow_files = sorted(WORKFLOWS_DIR.glob("*.json"))
        self.assertGreaterEqual(len(workflow_files), 3)
        for path in workflow_files:
            with self.subTest(workflow=path.name):
                report = validate_workflow.validate_file(path, None)
                self.assertTrue(report.ok, msg=f"{path.name}: {report.errors}")
                self.assertEqual(report.errors, [])

    def test_detects_duplicate_node_and_missing_link_target(self) -> None:
        broken_ui = {
            "nodes": [
                {"id": 1, "type": "KSampler", "inputs": [], "outputs": [{"links": [1]}]},
                {"id": 1, "type": "SaveImage", "inputs": [{"link": 1}], "outputs": []},
            ],
            "links": [[1, 1, 0, 99, 0, "IMAGE"]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text(json.dumps(broken_ui), encoding="utf-8")
            report = validate_workflow.validate_file(path, None)

        self.assertFalse(report.ok)
        joined = "\n".join(report.errors)
        self.assertIn("duplicate node id", joined)
        self.assertIn("missing node 99", joined)

    def test_detects_input_link_mismatch(self) -> None:
        mismatched_ui = {
            "nodes": [
                {"id": 1, "type": "EmptyLatentImage", "inputs": [], "outputs": [{"links": [1]}]},
                {"id": 2, "type": "KSampler", "inputs": [{"link": 42}], "outputs": []},
            ],
            "links": [[1, 1, 0, 2, 0, "LATENT"]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mismatch.json"
            path.write_text(json.dumps(mismatched_ui), encoding="utf-8")
            report = validate_workflow.validate_file(path, None)

        self.assertFalse(report.ok)
        self.assertTrue(any("expects link 42, found 1" in err for err in report.errors))

    def test_api_workflow_validation(self) -> None:
        valid_api = {
            "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024}},
            "2": {"class_type": "KSampler", "inputs": {"latent_image": ["1", 0]}},
        }
        broken_api = {
            "2": {"class_type": "KSampler", "inputs": {"latent_image": ["99", 0]}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            valid_path = Path(tmp) / "valid.api.json"
            broken_path = Path(tmp) / "broken.api.json"
            valid_path.write_text(json.dumps(valid_api), encoding="utf-8")
            broken_path.write_text(json.dumps(broken_api), encoding="utf-8")

            ok_report = validate_workflow.validate_file(valid_path, None)
            bad_report = validate_workflow.validate_file(broken_path, None)

        self.assertTrue(ok_report.ok)
        self.assertFalse(bad_report.ok)
        self.assertTrue(any("missing node 99" in err for err in bad_report.errors))

    def test_model_checks_and_strict_mode(self) -> None:
        workflow_doc = {
            "nodes": [
                {
                    "id": 1,
                    "type": "UnetLoaderGGUF",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["missing-model.gguf"],
                }
            ],
            "links": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wf_path = tmp_path / "model.json"
            models_dir = tmp_path / "models"
            models_dir.mkdir()
            wf_path.write_text(json.dumps(workflow_doc), encoding="utf-8")

            warn_report = validate_workflow.validate_file(wf_path, [models_dir])
            self.assertTrue(warn_report.ok)
            self.assertEqual(len(warn_report.warnings), 1)
            self.assertIn("missing-model.gguf", warn_report.warnings[0])

            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = validate_workflow.main(
                    [str(wf_path), "--models-dir", str(models_dir), "--strict"]
                )
            self.assertEqual(exit_code, 1)

            (models_dir / "unet").mkdir()
            (models_dir / "unet" / "missing-model.gguf").write_bytes(b"")
            clean_report = validate_workflow.validate_file(wf_path, [models_dir])
            self.assertTrue(clean_report.ok)
            self.assertEqual(clean_report.warnings, [])


class TestQueueWorkflow(unittest.TestCase):
    def test_load_workflow_accepts_api_and_rejects_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            api_path = Path(tmp) / "ok.api.json"
            ui_path = Path(tmp) / "ui.json"
            api_path.write_text(
                json.dumps({"1": {"class_type": "KSampler", "inputs": {"seed": 1}}}),
                encoding="utf-8",
            )
            ui_path.write_text(json.dumps({"nodes": [], "links": []}), encoding="utf-8")

            loaded = queue_workflow.load_workflow(api_path)
            self.assertIn("1", loaded)
            with self.assertRaises(SystemExit):
                queue_workflow.load_workflow(ui_path)

    def test_parse_value(self) -> None:
        self.assertEqual(queue_workflow.parse_value("12"), 12)
        self.assertAlmostEqual(queue_workflow.parse_value("1.5"), 1.5)
        self.assertIs(queue_workflow.parse_value("true"), True)
        self.assertEqual(queue_workflow.parse_value("[1, 2]"), [1, 2])
        self.assertEqual(queue_workflow.parse_value("euler"), "euler")

    def test_apply_overrides_and_errors(self) -> None:
        workflow = {"6": {"class_type": "KSampler", "inputs": {"steps": 25, "cfg": 1.0}}}
        queue_workflow.apply_overrides(workflow, ["6.steps=12", "6.sampler_name=euler"])
        self.assertEqual(workflow["6"]["inputs"]["steps"], 12)
        self.assertEqual(workflow["6"]["inputs"]["sampler_name"], "euler")

        for bad in ("missing_equals", ".field=1", "99.steps=5"):
            with self.subTest(override=bad):
                with self.assertRaises(SystemExit):
                    queue_workflow.apply_overrides(workflow, [bad])

    def test_apply_seed(self) -> None:
        workflow = {
            "1": {"class_type": "KSampler", "inputs": {"seed": 0}},
            "2": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        }
        changed = queue_workflow.apply_seed(workflow, 20261105)
        self.assertEqual(changed, 2)
        self.assertEqual(workflow["1"]["inputs"]["seed"], 20261105)
        self.assertEqual(workflow["2"]["inputs"]["noise_seed"], 20261105)

    def test_collect_outputs_and_check_status(self) -> None:
        entry = {
            "outputs": {
                "9": {
                    "images": [
                        {"filename": "out_00001_.png", "subfolder": "", "type": "output"}
                    ]
                }
            }
        }
        files = queue_workflow.collect_outputs(entry)
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0]["filename"], "out_00001_.png")
        self.assertEqual(files[0]["node"], "9")

        error_entry = {
            "status": {
                "status_str": "error",
                "messages": [
                    ["execution_error", {"node_id": "6", "node_type": "KSampler", "exception_message": "OOM"}]
                ],
            }
        }
        with self.assertRaises(queue_workflow.ComfyError) as ctx:
            queue_workflow.check_status(error_entry, "prompt-123")
        self.assertIn("node 6 (KSampler): OOM", str(ctx.exception))

    def test_unique_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            first = queue_workflow.unique_path(out_dir, "render.png")
            self.assertEqual(first, out_dir / "render.png")
            first.write_bytes(b"png")
            second = queue_workflow.unique_path(out_dir, "render.png")
            self.assertEqual(second, out_dir / "render-1.png")

    def test_discover_backend_uses_env_var(self) -> None:
        checked_urls: list[str] = []

        def fake_online(self_client) -> bool:
            checked_urls.append(self_client.base_url)
            return self_client.base_url == "http://127.0.0.1:9191"

        with mock.patch.dict(os.environ, {"COMFYUI_URL": "http://127.0.0.1:9191/"}):
            with mock.patch.object(queue_workflow.Comfy, "online", fake_online):
                client = queue_workflow.discover_backend(None)

        self.assertEqual(client.base_url, "http://127.0.0.1:9191")
        self.assertEqual(checked_urls, ["http://127.0.0.1:9191"])


class TestVramCleanup(unittest.TestCase):
    def test_cli_parser_defaults_and_subcommands(self) -> None:
        parser = vram_cleanup.build_parser()
        default_args = parser.parse_args([])
        self.assertIs(default_args.func, vram_cleanup.cmd_status)

        free_args = parser.parse_args(["free", "--gpu", "1", "--timeout", "5"])
        self.assertEqual(free_args.command, "free")
        self.assertEqual(free_args.gpu, 1)
        self.assertAlmostEqual(free_args.timeout, 5.0)

        watch_args = parser.parse_args(["watch", "--threshold", "2048", "--interval", "10"])
        self.assertEqual(watch_args.command, "watch")
        self.assertEqual(watch_args.threshold, 2048)
        self.assertAlmostEqual(watch_args.interval, 10.0)

    def test_query_gpus_parses_csv(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="0, NVIDIA GeForce RTX 3070, 8192, 1200, 6992, [N/A]\n",
            stderr="",
        )
        with mock.patch.object(vram_cleanup.subprocess, "run", return_value=completed):
            gpus = vram_cleanup.query_gpus()

        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["index"], 0)
        self.assertEqual(gpus[0]["name"], "NVIDIA GeForce RTX 3070")
        self.assertEqual(gpus[0]["total_mib"], 8192)
        self.assertEqual(gpus[0]["used_mib"], 1200)
        self.assertEqual(gpus[0]["free_mib"], 6992)
        self.assertEqual(gpus[0]["util"], -1)

    def test_comfy_vram_free_and_queue(self) -> None:
        client = vram_cleanup.Comfy("http://127.0.0.1:8000")

        def fake_get(path: str) -> dict:
            if path == "/system_stats":
                return {"devices": [{"vram_free": 4096 * vram_cleanup.MIB}]}
            if path == "/queue":
                return {"queue_running": [["a"]], "queue_pending": [["b"], ["c"]]}
            return {}

        with mock.patch.object(client, "get", side_effect=fake_get):
            self.assertEqual(client.vram_free_mib(), 4096)
            self.assertEqual(client.queue(), (1, 2))


if __name__ == "__main__":
    unittest.main()
