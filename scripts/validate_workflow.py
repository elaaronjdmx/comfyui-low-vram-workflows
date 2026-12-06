#!/usr/bin/env python3
"""Static validation for ComfyUI workflows.

Checks a workflow before it is queued: node/link integrity, slot consistency and
whether every referenced model file exists under a models directory.

Works with UI-format workflows (Workflow > Save), their subgraphs, and API-format
workflows (Workflow > Export (API)).

Usage
-----
    python validate_workflow.py workflows/*.json
    python validate_workflow.py workflows/*.json --models-dir "C:/ComfyUI/models"
    python validate_workflow.py workflow.json --strict --json

Exit codes: 0 valid, 1 errors found, 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

MODEL_SUFFIXES = (
    ".gguf",
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".sft",
    ".onnx",
)


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    @property
    def ok(self) -> bool:
        return not self.errors


def as_list(value) -> list:
    return value if isinstance(value, list) else []


def parse_link(link):
    """Accept both ComfyUI link encodings: [id, origin, slot, target, slot, type] and dict."""
    if isinstance(link, list) and len(link) >= 5:
        return {
            "id": link[0],
            "origin_id": link[1],
            "origin_slot": link[2],
            "target_id": link[3],
            "target_slot": link[4],
        }
    if isinstance(link, dict) and all(
        key in link
        for key in ("id", "origin_id", "origin_slot", "target_id", "target_slot")
    ):
        return link
    return None


def is_model_reference(value) -> bool:
    return isinstance(value, str) and value.lower().endswith(MODEL_SUFFIXES)


def graph_units(doc: dict) -> list[tuple[str, dict]]:
    """Yield the top-level graph plus every subgraph, with a readable label."""
    units = [("workflow", doc)]
    definitions = doc.get("definitions")
    if isinstance(definitions, dict):
        for index, subgraph in enumerate(as_list(definitions.get("subgraphs"))):
            if isinstance(subgraph, dict):
                name = subgraph.get("name") or f"subgraph {index}"
                units.append((f"subgraph '{name}'", subgraph))
    return units


def validate_ui_graph(label: str, graph: dict, report: Report) -> set[str]:
    """Validate a UI-format graph and return the model filenames it references."""
    referenced: set[str] = set()
    nodes_list = as_list(graph.get("nodes"))
    links_list = as_list(graph.get("links"))

    nodes: dict[str, dict] = {}
    for node in nodes_list:
        if not isinstance(node, dict):
            report.error(f"{label}: node entry is not an object")
            continue
        node_id = node.get("id")
        if node_id is None:
            report.error(f"{label}: node without id ({node.get('type')})")
            continue
        key = str(node_id)
        if key in nodes:
            report.error(f"{label}: duplicate node id {node_id}")
        nodes[key] = node

        for value in as_list(node.get("widgets_values")):
            if is_model_reference(value):
                referenced.add(value)

    graph_inputs = as_list(graph.get("inputs"))
    graph_outputs = as_list(graph.get("outputs"))
    virtual_input, virtual_output = -10, -20

    link_ids: set[str] = set()
    for raw_link in links_list:
        link = parse_link(raw_link)
        if link is None:
            report.error(f"{label}: malformed link {raw_link!r}")
            continue

        link_id = link["id"]
        origin_id = link["origin_id"]
        origin_slot = link["origin_slot"]
        target_id = link["target_id"]
        target_slot = link["target_slot"]

        link_key = str(link_id)
        if link_key in link_ids:
            report.error(f"{label}: duplicate link id {link_id}")
        link_ids.add(link_key)

        origin = nodes.get(str(origin_id))
        target = nodes.get(str(target_id))

        if origin is None and origin_id != virtual_input:
            report.error(f"{label}: link {link_id} starts at missing node {origin_id}")
            continue
        if target is None and target_id != virtual_output:
            report.error(f"{label}: link {link_id} ends at missing node {target_id}")
            continue

        if origin_id == virtual_input:
            if not isinstance(origin_slot, int) or not 0 <= origin_slot < len(graph_inputs):
                report.error(
                    f"{label}: link {link_id} uses invalid subgraph input slot {origin_slot}"
                )
            else:
                declared = as_list(graph_inputs[origin_slot].get("linkIds"))
                if declared and str(link_id) not in {str(x) for x in declared}:
                    report.error(
                        f"{label}: link {link_id} missing from subgraph input "
                        f"'{graph_inputs[origin_slot].get('name')}'"
                    )
        else:
            outputs = as_list(origin.get("outputs"))
            if not isinstance(origin_slot, int) or not 0 <= origin_slot < len(outputs):
                report.error(
                    f"{label}: link {link_id} uses invalid output slot {origin_slot} "
                    f"on node {origin_id} ({origin.get('type')})"
                )
            else:
                out_links = outputs[origin_slot].get("links")
                if isinstance(out_links, list):
                    if str(link_id) not in {str(x) for x in out_links}:
                        report.error(
                            f"{label}: link {link_id} missing from outputs of node {origin_id}"
                        )

        if target_id == virtual_output:
            if not isinstance(target_slot, int) or not 0 <= target_slot < len(graph_outputs):
                report.error(
                    f"{label}: link {link_id} uses invalid subgraph output slot {target_slot}"
                )
            else:
                declared = as_list(graph_outputs[target_slot].get("linkIds"))
                if declared and str(link_id) not in {str(x) for x in declared}:
                    report.error(
                        f"{label}: link {link_id} missing from subgraph output "
                        f"'{graph_outputs[target_slot].get('name')}'"
                    )
        else:
            inputs = as_list(target.get("inputs"))
            if not isinstance(target_slot, int) or not 0 <= target_slot < len(inputs):
                report.error(
                    f"{label}: link {link_id} uses invalid input slot {target_slot} "
                    f"on node {target_id} ({target.get('type')})"
                )
            else:
                expected = inputs[target_slot].get("link")
                if expected is not None and str(expected) != str(link_id):
                    report.error(
                        f"{label}: node {target_id} input {target_slot} expects link "
                        f"{expected}, found {link_id}"
                    )

    return referenced


def validate_api_graph(label: str, graph: dict, report: Report) -> set[str]:
    """Validate an API-format prompt (node id -> class_type + inputs)."""
    referenced: set[str] = set()
    nodes = {str(k): v for k, v in graph.items() if isinstance(v, dict)}

    for node_id, node in nodes.items():
        if "class_type" not in node:
            report.error(f"{label}: node {node_id} has no class_type")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for field, value in inputs.items():
            if is_model_reference(value):
                referenced.add(value)
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], (str, int))
                and isinstance(value[1], int)
            ):
                if str(value[0]) not in nodes:
                    report.error(
                        f"{label}: node {node_id}.{field} points to missing node {value[0]}"
                    )
    return referenced


def looks_like_api(graph: dict) -> bool:
    values = [v for v in graph.values() if isinstance(v, dict)]
    return bool(values) and all("class_type" in v for v in values)


def index_models(models_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in models_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES:
            index.setdefault(path.name.lower(), path)
    return index


def check_models(referenced: set[str], models_dirs: list[Path], report: Report) -> None:
    index: dict[str, Path] = {}
    for models_dir in models_dirs:
        for name, path in index_models(models_dir).items():
            index.setdefault(name, path)

    for name in sorted(referenced):
        key = name.replace("\\", "/").split("/")[-1].lower()
        if key not in index:
            locations = ", ".join(str(d) for d in models_dirs)
            report.warn(f"model not found under {locations}: {name}")


def validate_file(path: Path, models_dirs: list[Path] | None) -> Report:
    report = Report()
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report.error(f"cannot read JSON: {exc}")
        return report

    if not isinstance(doc, dict):
        report.error("top-level JSON value is not an object")
        return report

    referenced: set[str] = set()
    if "nodes" in doc:
        for label, graph in graph_units(doc):
            referenced |= validate_ui_graph(label, graph, report)
        node_count = len(as_list(doc.get("nodes")))
        link_count = len(as_list(doc.get("links")))
        summary = f"{node_count} nodes, {link_count} links, {len(graph_units(doc)) - 1} subgraphs"
    elif looks_like_api(doc):
        referenced |= validate_api_graph("prompt", doc, report)
        summary = f"{len(doc)} API nodes"
    else:
        report.error("not a ComfyUI workflow (no 'nodes' array and no API nodes)")
        return report

    if models_dirs:
        missing_dirs = [d for d in models_dirs if not d.is_dir()]
        for missing in missing_dirs:
            report.error(f"models directory does not exist: {missing}")
        existing = [d for d in models_dirs if d.is_dir()]
        if existing:
            check_models(referenced, existing, report)

    report.summary = summary  # type: ignore[attr-defined]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate ComfyUI workflow JSON files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("files", nargs="+", help="Workflow .json file(s).")
    parser.add_argument(
        "--models-dir",
        type=Path,
        action="append",
        default=None,
        metavar="DIR",
        help="ComfyUI models directory; repeat for extra_model_paths roots. "
        "Enables missing-model checks.",
    )
    parser.add_argument(
        "--strict", action="store_true", help="Treat missing models as errors."
    )
    parser.add_argument("--json", action="store_true", help="Machine-readable report.")
    args = parser.parse_args(argv)

    results = []
    failed = False
    for raw in args.files:
        path = Path(raw)
        if not path.is_file():
            print(f"{raw}: not a file", file=sys.stderr)
            failed = True
            continue

        report = validate_file(path, args.models_dir)
        if args.strict:
            report.errors.extend(report.warnings)
            report.warnings.clear()
        if report.errors:
            failed = True
        results.append(
            {
                "file": str(path),
                "ok": report.ok,
                "summary": getattr(report, "summary", ""),
                "errors": report.errors,
                "warnings": report.warnings,
            }
        )

        if args.json:
            continue

        print(f"{path}")
        print(f"  {'OK' if report.ok else 'FAILED'}: {getattr(report, 'summary', '')}")
        for message in report.errors:
            print(f"  error: {message}")
        for message in report.warnings:
            print(f"  warning: {message}")

    if args.json:
        print(json.dumps(results, indent=2))

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
