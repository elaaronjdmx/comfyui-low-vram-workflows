# Contributing to comfyui-low-vram-workflows

Thanks for helping improve these 8 GB ComfyUI pipelines and CLI tools.

## Prerequisites

- **Python 3.10+** (standard library only — no `pip install` or virtual environment required).
- **ComfyUI** (optional for local workflow execution; not required to run static validation or unit tests).

## Adding or Updating Workflows

1. **Use relative model filenames only.** Never commit absolute local paths (e.g., `C:/...` or `/home/...`) inside workflow JSON files.
2. **Never commit model weights or secrets.** Do not add `.gguf`, `.safetensors`, `.ckpt`, API keys, tokens, or `extra_model_paths.yaml` files.
3. **Document dependencies.** If a workflow introduces a new model file or custom node pack, list it in [README.md](README.md) under *Required model files* and *Required custom nodes*.
4. **Keep scripts dependency-free.** Changes under `scripts/` must use only the Python standard library.

## Before Opening a Pull Request

Run both checks from the repository root and ensure they pass with zero errors:

```bash
python scripts/validate_workflow.py workflows/*.json
python -m unittest discover -s tests -v
```

## Issues & Pull Requests

- Link any relevant issue or roadmap item in your PR description.
- When reporting workflow or benchmark issues, include your GPU model, VRAM size, OS, and ComfyUI version/build.
