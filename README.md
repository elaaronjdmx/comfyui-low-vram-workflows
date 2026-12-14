# ComfyUI Low-VRAM Pipelines & Quantized Model Workflows

ComfyUI workflows and command-line tooling for running modern diffusion models on a single **8 GB consumer GPU**, without falling back to cloud inference.

Every `.json` in `workflows/` comes from my local ComfyUI setup. The files are not stripped-down demos: they keep the reference-image switches, LoRA slots and prompt-enhancer nodes that make them usable day to day. Each one is checked link-by-link by [`scripts/validate_workflow.py`](scripts/validate_workflow.py) before it goes into the repository.

```
comfyui-low-vram-workflows/
├── README.md
├── workflows/
│   ├── qwen-image-2.1-gguf-t2i.json
│   ├── qwen-image-2.1-turbo-6step-edit.json
│   └── flux1-schnell-gguf-4step.json
├── scripts/
│   ├── vram_cleanup.py
│   ├── validate_workflow.py
│   └── queue_workflow.py
└── docs/
    └── benchmark-methodology.md
```

## Why this exists

An RTX 3070 has 8 GB of VRAM. A 20B-parameter Qwen-Image stack in fp16 does not fit in 8 GB — not even close. The usual answer is "use a cloud API", which defeats the point of a local, private, always-available pipeline.

This repository is the other answer: quantize the right tensors, offload the right encoders, and cut the sampler down to the number of steps the model actually needs. The result is a local stack that produces usable images in seconds, with the whole workflow visible and editable as JSON.

## Hardware and software baseline

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3070, 8 GB GDDR6 |
| Driver | 621.35 |
| System RAM | 32 GB DDR4 (used for encoder offloading) |
| OS | Windows 11 |
| Backend | ComfyUI Desktop (portable install), PyTorch CUDA |
| Frontend port | `8000` (Desktop) / `8188` (classic) — the scripts auto-detect both |

## What is optimized

| Constraint on 8 GB | Approach used here |
|---|---|
| Large text encoders do not fit beside the diffusion model | INT8 `qwen3vl_8b_int8_convrot`, FP8 `t5xxl_fp8_e4m3fn`, sequential CPU offload |
| fp16 diffusion weights exceed VRAM | GGUF (`Q8_0`, `Q4_K_S`) through ComfyUI-GGUF, plus INT8 `convrot` safetensors |
| Sampling is too slow for iteration | Distilled schedules: 4 steps (Flux Schnell) and 6 steps (Qwen-Image 2.1 turbo) at CFG 1.0 |
| Workflows silently break after model swaps | `validate_workflow.py` verifies links, slots and every referenced checkpoint before queueing |
| VRAM stays occupied between runs | `vram_cleanup.py` unloads models through ComfyUI's `/free` endpoint and reports what was reclaimed |
| Queueing jobs by hand from the UI | `queue_workflow.py` submits API-format workflows, overrides seeds/parameters and downloads results |

## Workflows

### 1. `qwen-image-2.1-gguf-t2i.json` — Qwen-Image 2.1, Q8_0 GGUF

Text-to-image with the diffusion model loaded as **GGUF Q8_0** via `UnetLoaderGGUF`. This is the quality baseline of the repository: Q8_0 keeps the weights close to fp16 quality while staying inside 8 GB.

| Node | Value |
|---|---|
| Diffusion model | `qwen-image-2.1-Q8_0.gguf` |
| Text encoder | `qwen3vl_8b_int8_convrot.safetensors` (INT8, `qwen_image`) |
| VAE | `qwen_image_2.1_vae_bf16.safetensors` |
| Sampler | `euler` / `simple`, 25 steps, CFG **1.0** |
| Resolution | `ResolutionSelector`: 16:9, 1 MP, multiple of 32 |
| LoRA | `Power Lora Loader (rgthree)` slot left empty for stacking |

Two behaviors worth knowing, and both are documented inside the workflow as notes:

- **CFG must stay at 1.0.** Qwen-Image 2.1 is distilled; raising CFG burns the image instead of strengthening the prompt, and the negative prompt has no effect at CFG 1.0.
- The `Reference image switch` turns the graph into reference-guided generation: the loaded image is passed to the text encoder as a depth reference and the sampler takes its latent size from the reference instead of `EmptyLatentImage`. With the switch off it is pure text-to-image.

### 2. `qwen-image-2.1-turbo-6step-edit.json` — 6-step INT8 pipeline

Fast iteration and reference editing in a single graph, built as a ComfyUI subgraph (`Image Edit (Qwen Image 2.1)`) so the whole edit stack stays reusable.

| Node | Value |
|---|---|
| Diffusion model | `qwen_image_2.1_int8_convrot.safetensors` (INT8) |
| Text encoder | `qwen3vl_8b_int8_convrot.safetensors` |
| Prompt enhancer encoder | `qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors` |
| VAE | `qwen_image_2.1_vae_bf16.safetensors` |
| Sampler | `euler` / `simple`, **6 steps**, CFG 1.0 |
| Extras | `QwenImage21Cache`, LLM prompt enhancer (`TextGenerate`), `ImageCompare`, `SaveImageAdvanced` |

The 6-step schedule is what makes this graph practical for iteration: reference edits finish in a fraction of the time of the 25-step baseline, and the side-by-side `ImageCompare` node removes the "open two files and squint" step.

### 3. `flux1-schnell-gguf-4step.json` — Flux.1 Schnell, Q4_K_S

The smallest and fastest pipeline in the repo, useful as a composition/sketch model before spending time on Qwen.

| Node | Value |
|---|---|
| Diffusion model | `flux1-schnell-Q4_K_S.gguf` |
| Text encoders | `t5xxl_fp8_e4m3fn.safetensors` + `clip_l.safetensors` (`DualCLIPLoader`, type `flux`) |
| VAE | `ae.safetensors` |
| Sampler | `euler` / `simple`, **4 steps**, CFG 1.0 |
| Resolution | 1024 × 1024 |

## Required model files

The JSON files reference models by filename, never by absolute path. Drop the files into the matching ComfyUI folders:

| Folder | Files |
|---|---|
| `models/unet` (or `models/diffusion_models`) | `qwen-image-2.1-Q8_0.gguf`, `flux1-schnell-Q4_K_S.gguf` |
| `models/diffusion_models` | `qwen_image_2.1_int8_convrot.safetensors` |
| `models/text_encoders` | `qwen3vl_8b_int8_convrot.safetensors`, `qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors`, `t5xxl_fp8_e4m3fn.safetensors`, `clip_l.safetensors` |
| `models/vae` | `qwen_image_2.1_vae_bf16.safetensors`, `ae.safetensors` |

No model weights are vendored in this repository. Download them from their original publishers and follow their licenses.

## Required custom nodes

| Pack | Needed for |
|---|---|
| [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) | `UnetLoaderGGUF` in both GGUF workflows |
| [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) | `Power Lora Loader (rgthree)` in the Qwen GGUF workflow |
| [comfy-image-saver](https://github.com/alexprut/ComfyUI-Image-Saver) | `SaveImageAdvanced` in the turbo pipeline |
| [ComfyUI-Manager](https://github.com/Comfy-Org/ComfyUI-Manager) | installing the packs above |

`ResolutionSelector`, `ComfySwitchNode`, `QwenImage21Cache`, `BatchImagesNode`, `ImageCompare`, `TextGenerate` and `TextEncodeQwenImage21` are provided by the ComfyUI build used here; update ComfyUI if any of them is missing.

## Scripts

All three scripts use only the Python standard library. No `pip install` step, no virtualenv required.

### `scripts/vram_cleanup.py`

VRAM housekeeping with a CLI instead of a task manager.

```bash
# GPU memory, ComfyUI backend state and queue length
python scripts/vram_cleanup.py status

# Ask ComfyUI to unload models and release cached VRAM, then report the delta
python scripts/vram_cleanup.py free

# Keep at least 1500 MiB free, checking every 20 s (Ctrl+C to stop)
python scripts/vram_cleanup.py watch --threshold 1500 --interval 20
```

`free` calls ComfyUI's `/free` endpoint with `unload_models` and `free_memory`, then polls `/system_stats` until `vram_free` stops increasing, so the number printed is the memory actually reclaimed. Use `--json` for machine-readable output.

### `scripts/validate_workflow.py`

Static validation of a ComfyUI workflow before you waste a queue slot on it.

```bash
python scripts/validate_workflow.py workflows/*.json --models-dir "C:/path/to/ComfyUI/models"
```

If your models are split across several roots, repeat `--models-dir` and every root is indexed:

```bash
python scripts/validate_workflow.py workflows/*.json \
  --models-dir "C:/ComfyUI/models" --models-dir "F:/ComfyUI-Models"
```

It checks:

- duplicate node IDs and links pointing to missing nodes or slots,
- link IDs that disagree between an output slot and its input consumer,
- model filenames referenced in node widgets that are not present under `--models-dir`,
- subgraphs and API-format workflows as well as the top-level graph.

Exits with code `1` on errors, so it can be dropped into CI or a pre-commit hook. Add `--strict` to treat missing model files as errors, and `--json` for a machine-readable report.

### `scripts/queue_workflow.py`

Headless submission for API-format workflows (in ComfyUI: **Workflow → Export (API)**).

```bash
# Queue and wait for completion, downloading the images
python scripts/queue_workflow.py workflows/api/qwen-t2i.api.json --output-dir out/

# Reproducible run with a fixed seed
python scripts/queue_workflow.py workflow.api.json --seed 20261105

# Override any input: <node_id>.<input>=<value>
python scripts/queue_workflow.py workflow.api.json --set 6.steps=12 --set 6.cfg=1.0

# Fire and forget
python scripts/queue_workflow.py workflow.api.json --no-wait
```

The script prints the prompt ID, polls `/history/<id>`, saves every output file and writes `manifest.json` next to them. Node-level errors reported by ComfyUI are printed with their node ID and class so they are easy to locate in the graph.

This is the piece that makes the repository interesting for agent work: once a workflow is queueable from a script, an LLM can generate or modify parameters and run it without a human driving the canvas.

## Benchmarking methodology

`docs/benchmark-methodology.md` documents the protocol used to compare pipelines: one subject, one composition, fixed seed (`20261105`), fixed `832 × 1248` output, only sampler/CFG/steps changing between runs. The goal is to remove confounders before drawing conclusions about a model, instead of eyeballing outputs produced under different conditions.

## Quick start

```bash
git clone https://github.com/elaaronjdmx/comfyui-low-vram-workflows.git
cd comfyui-low-vram-workflows
```

1. Install the custom nodes listed above and restart ComfyUI.
2. Drag any file from `workflows/` onto the ComfyUI canvas.
3. Let ComfyUI-Manager resolve missing nodes, then point the loaders at your local model paths.
4. Validate before queueing:

```bash
python scripts/validate_workflow.py workflows/qwen-image-2.1-gguf-t2i.json --models-dir "C:/path/to/ComfyUI/models"
```

## Agent-Driven Workflow Goals

The long-term goal is to close the loop between coding/reasoning agents and local image generation:

1. **Prompt → workflow.** An agent inspects a workflow's API JSON, selects the pipeline (Qwen GGUF, Qwen turbo, Flux Schnell), and emits validated parameter changes instead of free-form edits that fail at queue time.
2. **Reproducible local benchmarking.** Run the same prompt, resolution, and seed across local 8 GB pipelines and record wall time, peak VRAM, and output quality under identical conditions (see [`docs/benchmark-methodology.md`](docs/benchmark-methodology.md)).
3. **Closed-loop iteration.** A code agent modifies a workflow, `validate_workflow.py` rejects broken graphs before queueing, `queue_workflow.py` executes valid runs and writes `manifest.json`, and `vram_cleanup.py` keeps the GPU usable between runs.

## Testing

Validate all shipped workflows and run the standard-library test suite (no external dependencies required):

```bash
python scripts/validate_workflow.py workflows/*.json
python -m unittest discover -s tests -v
```

## Notes and limitations

- Some graphs started from ComfyUI's official Qwen-Image 2.1 subgraph template and were adapted to the quantized checkpoints listed above; the GGUF text-to-image graph follows the ComfyUI-GGUF loader conventions.
- The workflows were built for a specific ComfyUI build. Node names in `core` change between releases; ComfyUI-Manager will flag anything missing.
- `qwen_image_2.1_int8_convrot` and the `qwen3vl` encoders are community quantizations. Their quality is close to, but not identical to, the fp16 originals.
- No API keys, tokens or personal paths are stored in this repository. Model weights are not redistributed.
- These pipelines are tuned for 8 GB. On a larger card, raise resolution and step count before changing quantization.

## Contributing & Security

- See [CONTRIBUTING.md](CONTRIBUTING.md) for workflow validation checks, testing, and pull request guidelines.
- See [SECURITY.md](SECURITY.md) for vulnerability reporting and local endpoint safety notes.

## License

MIT. See [LICENSE](LICENSE).
