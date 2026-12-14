#!/usr/bin/env python3
"""Queue an API-format ComfyUI workflow, wait for it and download the outputs.

In ComfyUI use Workflow > Export (API) to obtain the JSON this script expects.

Usage
-----
    python queue_workflow.py workflow.api.json
    python queue_workflow.py workflow.api.json --seed 20261105 --output-dir out
    python queue_workflow.py workflow.api.json --set 6.steps=12 --set 6.cfg=1.0
    python queue_workflow.py workflow.api.json --no-wait

Standard library only. ComfyUI's /prompt, /history and /view endpoints are used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

DEFAULT_PORTS = (8000, 8188)
SEED_NODES = {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"}


# --------------------------------------------------------------------------
# Workflow handling
# --------------------------------------------------------------------------


def load_workflow(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read {path}: {exc}")
    if not isinstance(data, dict) or not data:
        raise SystemExit(f"{path}: expected a non-empty JSON object")
    if "nodes" in data and isinstance(data["nodes"], list):
        raise SystemExit(
            f"{path} is a UI workflow. In ComfyUI choose Workflow > Export (API)."
        )
    if not all(isinstance(v, dict) and "class_type" in v for v in data.values()):
        raise SystemExit(f"{path}: not an API-format workflow (missing class_type)")
    return data


def parse_value(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def apply_overrides(workflow: dict, assignments: list[str]) -> None:
    for assignment in assignments:
        target, sep, raw = assignment.partition("=")
        if not sep:
            raise SystemExit(f"--set expects <node>.<input>=<value>, got {assignment!r}")
        node_id, sep, field = target.partition(".")
        if not sep or not field:
            raise SystemExit(f"--set expects <node>.<input>=<value>, got {assignment!r}")
        if node_id not in workflow:
            raise SystemExit(f"--set: node {node_id} is not in the workflow")
        workflow[node_id].setdefault("inputs", {})[field] = parse_value(raw)


def apply_seed(workflow: dict, seed: int) -> int:
    changed = 0
    for node in workflow.values():
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for field in ("seed", "noise_seed"):
            if field in inputs:
                inputs[field] = seed
                changed += 1
    return changed


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


class ComfyError(RuntimeError):
    pass


class Comfy:
    def __init__(self, base_url: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _url(self, path: str) -> str:
        return self.base_url + path

    def get_json(self, path: str) -> dict:
        with urllib.request.urlopen(self._url(path), timeout=self.timeout) as response:
            return json.loads(response.read() or b"{}")

    def post_json(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self._url(path),
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise ComfyError(f"HTTP {exc.code} on {path}: {detail}") from exc

    def download(self, filename: str, subfolder: str, kind: str, dest: Path) -> Path:
        query = urllib.parse.urlencode(
            {"filename": filename, "subfolder": subfolder, "type": kind}
        )
        with urllib.request.urlopen(
            self._url(f"/view?{query}"), timeout=self.timeout
        ) as response:
            dest.write_bytes(response.read())
        return dest

    def online(self) -> bool:
        try:
            self.get_json("/system_stats")
            return True
        except (urllib.error.URLError, OSError, ValueError):
            return False


def discover_backend(explicit: str | None) -> Comfy:
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("COMFYUI_URL"):
        candidates.append(os.environ["COMFYUI_URL"])
    candidates.extend(f"http://127.0.0.1:{port}" for port in DEFAULT_PORTS)

    seen: set[str] = set()
    for candidate in candidates:
        url = candidate.rstrip("/")
        if not url or url in seen:
            continue
        seen.add(url)
        client = Comfy(url, timeout=15.0)
        if client.online():
            return client
    raise SystemExit(
        "ComfyUI is not reachable. Start it or pass --url http://host:port."
    )


# --------------------------------------------------------------------------
# Queue / history
# --------------------------------------------------------------------------


def submit(client: Comfy, workflow: dict, client_id: str) -> tuple[str, int | None]:
    payload = {"prompt": workflow, "client_id": client_id}
    response = client.post_json("/prompt", payload)

    node_errors = response.get("node_errors") or {}
    if node_errors:
        lines = ["ComfyUI rejected the workflow:"]
        for node_id, info in node_errors.items():
            errors = info.get("errors") or []
            for error in errors:
                lines.append(
                    f"  node {node_id} ({info.get('class_type')}): "
                    f"{error.get('message')} - {error.get('details')}"
                )
        raise ComfyError("\n".join(lines))

    prompt_id = response.get("prompt_id")
    if not prompt_id:
        raise ComfyError(f"unexpected /prompt response: {response}")
    return prompt_id, response.get("number")


def wait_for(client: Comfy, prompt_id: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history = client.get_json(f"/history/{prompt_id}")
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(1.0)
    raise ComfyError(f"prompt {prompt_id} did not finish within {timeout:.0f}s")


def check_status(entry: dict, prompt_id: str) -> None:
    status = entry.get("status") or {}
    if status.get("status_str") != "error":
        return
    messages = []
    for message in status.get("messages") or []:
        if isinstance(message, list) and len(message) == 2:
            kind, data = message
            if kind == "execution_error":
                messages.append(
                    f"node {data.get('node_id')} ({data.get('node_type')}): "
                    f"{data.get('exception_message', '').strip()}"
                )
    raise ComfyError(
        f"prompt {prompt_id} failed\n" + ("\n".join(messages) or "no details")
    )


def collect_outputs(entry: dict) -> list[dict]:
    files = []
    for node_id, output in (entry.get("outputs") or {}).items():
        for kind in ("images", "gifs", "videos", "audio"):
            for item in output.get(kind) or []:
                if isinstance(item, dict) and item.get("filename"):
                    files.append(
                        {
                            "node": node_id,
                            "kind": kind,
                            "filename": item["filename"],
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        }
                    )
    return files


def unique_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem, suffix = candidate.stem, candidate.suffix
    for index in range(1, 1000):
        candidate = directory / f"{stem}-{index}{suffix}"
        if not candidate.exists():
            return candidate
    raise ComfyError(f"cannot find a free filename for {filename}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Queue an API-format ComfyUI workflow and download its outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("workflow", type=Path, help="API-format workflow JSON.")
    parser.add_argument(
        "--url",
        default=None,
        help="ComfyUI base URL. Defaults to COMFYUI_URL, then 127.0.0.1:8000 and :8188.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NODE.INPUT=VALUE",
        help="Override an input; repeatable.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Set every seed input.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Download directory."
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="Seconds to wait for completion."
    )
    parser.add_argument(
        "--no-wait", action="store_true", help="Submit and exit without waiting."
    )
    args = parser.parse_args(argv)

    workflow = load_workflow(args.workflow)
    apply_overrides(workflow, args.set)
    if args.seed is not None:
        changed = apply_seed(workflow, args.seed)
        if changed == 0:
            print("warning: --seed given but no seed inputs were found", file=sys.stderr)

    client = discover_backend(args.url)
    client_id = str(uuid.uuid4())

    try:
        prompt_id, number = submit(client, workflow, client_id)
    except ComfyError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    queue_note = f" (job #{number})" if number is not None else ""
    print(f"queued {prompt_id}{queue_note}")
    if args.no_wait:
        return 0

    started = time.monotonic()
    try:
        entry = wait_for(client, prompt_id, args.timeout)
        check_status(entry, prompt_id)
    except ComfyError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    elapsed = time.monotonic() - started
    files = collect_outputs(entry)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for item in files:
        destination = unique_path(args.output_dir, item["filename"])
        client.download(item["filename"], item["subfolder"], item["type"], destination)
        saved.append({**item, "path": str(destination)})
        print(f"saved {destination}")

    manifest = {
        "prompt_id": prompt_id,
        "workflow": str(args.workflow),
        "elapsed_seconds": round(elapsed, 2),
        "outputs": saved,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"done in {elapsed:.1f}s, {len(saved)} file(s), manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
