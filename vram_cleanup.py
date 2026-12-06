#!/usr/bin/env python3
"""VRAM housekeeping for ComfyUI on 8 GB GPUs.

Commands
--------
status   GPU memory, ComfyUI backend state and queue length.
free     Ask ComfyUI to unload models and release cached VRAM.
watch    Free on demand whenever free VRAM drops below a threshold.

Standard library only. Works on Windows and Linux.

Examples
--------
    python vram_cleanup.py status
    python vram_cleanup.py free
    python vram_cleanup.py watch --threshold 1500 --interval 20
    python vram_cleanup.py status --json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

MIB = 1024 * 1024
DEFAULT_PORTS = (8000, 8188)
DEFAULT_TIMEOUT = 15.0


# --------------------------------------------------------------------------
# GPU query (nvidia-smi)
# --------------------------------------------------------------------------


def nvidia_smi_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def query_gpus() -> list[dict]:
    """Return one dict per GPU: index, name, total_mib, used_mib, free_mib, util."""
    fields = "index,name,memory.total,memory.used,memory.free,utilization.gpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError(f"nvidia-smi failed: {exc}") from exc

    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue

        def number(value: str, default: int = 0) -> int:
            try:
                return int(float(value))
            except ValueError:
                return default

        gpus.append(
            {
                "index": number(parts[0]),
                "name": parts[1],
                "total_mib": number(parts[2]),
                "used_mib": number(parts[3]),
                "free_mib": number(parts[4]),
                "util": number(parts[5], -1),
            }
        )
    return gpus


def gpu_free_mib(index: int = 0) -> int:
    for gpu in query_gpus():
        if gpu["index"] == index:
            return gpu["free_mib"]
    raise RuntimeError(f"GPU index {index} not found")


def gpu_processes() -> list[str]:
    """Best-effort list of compute processes holding VRAM."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


# --------------------------------------------------------------------------
# ComfyUI client
# --------------------------------------------------------------------------


class Comfy:
    def __init__(self, base_url: str, timeout: float = DEFAULT_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, payload: dict | None = None) -> dict:
        url = self.base_url + path
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            body = response.read()
        return json.loads(body) if body else {}

    def get(self, path: str) -> dict:
        return self._request(path)

    def post(self, path: str, payload: dict | None = None) -> dict:
        return self._request(path, payload if payload is not None else {})

    def stats(self) -> dict:
        return self.get("/system_stats")

    def vram_free_mib(self) -> int | None:
        try:
            stats = self.stats()
            devices = stats.get("devices") or []
            if not devices:
                return None
            return int(devices[0].get("vram_free", 0)) // MIB
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            return None

    def queue(self) -> tuple[int, int]:
        data = self.get("/queue")
        return len(data.get("queue_running") or []), len(data.get("queue_pending") or [])

    def free(self) -> None:
        self.post("/free", {"unload_models": True, "free_memory": True})


def discover_backend(explicit: str | None) -> Comfy | None:
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("COMFYUI_URL"):
        candidates.append(os.environ["COMFYUI_URL"])
    candidates.extend(f"http://127.0.0.1:{port}" for port in DEFAULT_PORTS)

    seen: set[str] = set()
    for candidate in candidates:
        url = candidate.rstrip("/")
        if url in seen:
            continue
        seen.add(url)
        client = Comfy(url)
        try:
            client.stats()
            return client
        except (urllib.error.URLError, OSError, ValueError):
            continue
    return None


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> int:
    gpus = query_gpus()
    backend = discover_backend(args.url)

    backend_info: dict = {"url": backend.base_url if backend else None, "online": False}
    if backend:
        try:
            stats = backend.stats()
            devices = stats.get("devices") or []
            device = devices[0] if devices else {}
            running, pending = backend.queue()
            backend_info = {
                "url": backend.base_url,
                "online": True,
                "version": (stats.get("system") or {}).get("comfyui_version"),
                "device": device.get("name"),
                "vram_free_mib": int(device.get("vram_free", 0)) // MIB,
                "vram_total_mib": int(device.get("vram_total", 0)) // MIB,
                "queue_running": running,
                "queue_pending": pending,
            }
        except (urllib.error.URLError, OSError, ValueError):
            backend_info["online"] = False

    if args.json:
        print(json.dumps({"gpus": gpus, "comfyui": backend_info}, indent=2))
        return 0

    for gpu in gpus:
        util = f"{gpu['util']}%" if gpu["util"] >= 0 else "n/a"
        print(
            f"GPU {gpu['index']}: {gpu['name']}  "
            f"{gpu['used_mib']} / {gpu['total_mib']} MiB used, "
            f"{gpu['free_mib']} MiB free, util {util}"
        )

    if not backend_info["online"]:
        print("ComfyUI: offline (no /system_stats on the usual ports)")
        if args.processes:
            for line in gpu_processes():
                print(f"  process: {line}")
        return 0

    print(
        f"ComfyUI: {backend_info['url']}  version {backend_info.get('version') or '?'}  "
        f"device {backend_info.get('device') or '?'}  "
        f"VRAM free {backend_info['vram_free_mib']} / {backend_info['vram_total_mib']} MiB"
    )
    print(
        f"Queue: {backend_info['queue_running']} running, "
        f"{backend_info['queue_pending']} pending"
    )
    if args.processes:
        for line in gpu_processes():
            print(f"  process: {line}")
    return 0


def cmd_free(args: argparse.Namespace) -> int:
    backend = discover_backend(args.url)
    if backend is None:
        print(
            "ComfyUI is not reachable. Start ComfyUI or pass --url http://host:port.",
            file=sys.stderr,
        )
        return 1

    before_free = gpu_free_mib(args.gpu)
    before_backend = backend.vram_free_mib()

    try:
        backend.free()
    except (urllib.error.URLError, OSError) as exc:
        print(f"POST /free failed: {exc}", file=sys.stderr)
        return 1

    # Models are unloaded asynchronously; poll until the reading stabilises.
    deadline = time.monotonic() + args.timeout
    last = before_backend
    stable = 0
    while time.monotonic() < deadline:
        time.sleep(0.5)
        current = backend.vram_free_mib()
        if current is None:
            break
        if last is not None and current == last:
            stable += 1
            if stable >= 2:
                break
        else:
            stable = 0
        last = current

    after_free = gpu_free_mib(args.gpu)
    after_backend = backend.vram_free_mib()

    if args.json:
        print(
            json.dumps(
                {
                    "gpu": {"before_mib": before_free, "after_mib": after_free},
                    "comfyui": {
                        "before_mib": before_backend,
                        "after_mib": after_backend,
                    },
                },
                indent=2,
            )
        )
        return 0

    print(f"nvidia-smi free VRAM: {before_free} -> {after_free} MiB "
          f"({after_free - before_free:+d})")
    if before_backend is not None and after_backend is not None:
        print(f"ComfyUI vram_free:   {before_backend} -> {after_backend} MiB "
              f"({after_backend - before_backend:+d})")
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    backend = discover_backend(args.url)
    if backend is None:
        print(
            "ComfyUI is not reachable; watch needs /free. "
            "Start ComfyUI or pass --url.",
            file=sys.stderr,
        )
        return 1

    print(
        f"Watching GPU {args.gpu}: freeing below {args.threshold} MiB free, "
        f"every {args.interval}s. Ctrl+C to stop."
    )
    try:
        while True:
            free = gpu_free_mib(args.gpu)
            stamp = time.strftime("%H:%M:%S")
            if free < args.threshold:
                print(f"[{stamp}] free {free} MiB < {args.threshold} MiB, unloading models")
                try:
                    backend.free()
                except (urllib.error.URLError, OSError) as exc:
                    print(f"[{stamp}] /free failed: {exc}")
                time.sleep(1.0)
                print(f"[{stamp}] free after unload: {gpu_free_mib(args.gpu)} MiB")
            else:
                print(f"[{stamp}] free {free} MiB, ok")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VRAM housekeeping for ComfyUI on 8 GB GPUs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--url",
        default=None,
        help="ComfyUI base URL. Defaults to COMFYUI_URL, then 127.0.0.1:8000 and :8188.",
    )
    parser.add_argument("--json", action="store_true", help="Machine-readable output.")
    parser.set_defaults(func=cmd_status, command="status")

    sub = parser.add_subparsers(dest="command")

    status = sub.add_parser("status", help="Show GPU and ComfyUI state.")
    status.add_argument("--processes", action="store_true", help="List compute processes.")
    status.set_defaults(func=cmd_status)

    free = sub.add_parser("free", help="Unload models and release cached VRAM.")
    free.add_argument("--gpu", type=int, default=0, help="GPU index for nvidia-smi.")
    free.add_argument(
        "--timeout", type=float, default=15.0, help="Seconds to wait for unloading."
    )
    free.set_defaults(func=cmd_free)

    watch = sub.add_parser("watch", help="Free VRAM whenever it drops below a threshold.")
    watch.add_argument("--gpu", type=int, default=0, help="GPU index for nvidia-smi.")
    watch.add_argument(
        "--threshold", type=int, default=1500, help="Minimum free VRAM in MiB."
    )
    watch.add_argument("--interval", type=float, default=20.0, help="Check interval (s).")
    watch.set_defaults(func=cmd_watch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not nvidia_smi_available():
        print("nvidia-smi not found in PATH.", file=sys.stderr)
        return 2

    try:
        return args.func(args)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
