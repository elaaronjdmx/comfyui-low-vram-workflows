# Security Policy

## Supported Versions

Security fixes apply to the `main` branch and the latest tagged release.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories:
- https://github.com/elaaronjdmx/comfyui-low-vram-workflows/security/advisories/new

Include a clear description of the issue, reproduction steps, and potential impact.

## Security Model Notes

- All CLI scripts under `scripts/` use only the Python standard library and have no third-party runtime dependencies.
- `scripts/vram_cleanup.py` and `scripts/queue_workflow.py` communicate only with the local or explicitly configured ComfyUI HTTP server (`http://127.0.0.1:8000` / `:8188` by default, or `COMFYUI_URL` / `--url`). They do not send telemetry or contact external services.
- This repository never bundles model weights, API keys, or credentials. Keep `.env`, `*.key`, `*.pem`, and `extra_model_paths.yaml` untracked (see `.gitignore`).
