# Benchmark methodology: one subject across four pipelines

The point of a benchmark is to answer a single question: **which pipeline gets closest to the intent, holding everything else constant?** Changing model, sampler, prompt and resolution at the same time produces screenshots, not data.

This protocol was used to compare two Qwen-Image configurations, Flux dev and Krea2 on an RTX 3070 (8 GB).

## Variables held fixed

| Variable | Value | Reason |
|---|---|---|
| Subject | Same person, same wardrobe, same pose | If the subject changes, the comparison is meaningless |
| Lighting | Same warm key light + magenta rim | Lighting is the strongest tell of a model's behaviour |
| Framing | Medium close-up, 35 mm, f/1.8 | Comparable 1:1 across models |
| Resolution | 832 × 1248 (2:3, 1 MP, multiple of 32) | Valid for both Qwen and Flux latents |
| Seed | `20261105` | Reproducible per pipeline |
| Negative prompt | One per pipeline, unchanged between runs | Each model tolerates a different negative |

The seed does not produce identical noise across different architectures, so outputs are not comparable bit to bit. It does make each pipeline's own run repeatable.

## Pipelines compared

| Run | Pipeline | Sampler | Scheduler | CFG | Steps |
|---|---|---|---|---|---|
| 1 | Qwen-Image 2.1 (style in positive prompt) | `euler` | `simple` | 1.5 | 30 |
| 2 | Qwen-Image 2.1 (explicit negative prompt) | `dpmpp_2m_sde_gpu` | `sgm_uniform` | 3.0 | 30 |
| 3 | Flux dev | `euler` | `simple` | 1.0 (guidance 3.5) | 20 |
| 4 | Krea2 (hosted UI) | — | — | — | — |

## Why separate workflow files

Runs 1 and 2 change both sampler and CFG. They cannot share a queue: ComfyUI's batch mode repeats a graph, it does not mutate sampler settings between items. Each configuration is therefore a separate workflow with its own seed, so a run never depends on the previous state of the UI or on queue order.

## What to record per run

| Metric | How |
|---|---|
| Wall time | From queue to last output, same machine, cold start excluded |
| Peak VRAM | `nvidia-smi --query-gpu=memory.used --format=csv -lms 250` during the run |
| Steps / CFG | Read back from the workflow, not from memory |
| Subject fidelity | 1–5, same person as the reference |
| Prompt adherence | 1–5, clothing, pose, framing and lighting |
| Artifacts | Hands, text, background coherence — free text |

## Results template

Fill this after running the four pipelines. Numbers belong to the machine, not to the model in the abstract; always state the GPU and driver alongside them.

| Run | Pipeline | Wall time (s) | Peak VRAM (MiB) | Subject | Adherence | Notes |
|---|---|---|---|---|---|---|
| 1 | Qwen GGUF Q8_0 | | | | | |
| 2 | Qwen INT8 turbo | | | | | |
| 3 | Flux Schnell Q4_K_S | | | | | |
| 4 | Krea2 (hosted) | | | | | |

## Practical notes

- Run one pipeline at a time and let VRAM settle between runs; otherwise the peak measurement includes the previous model's allocator cache. `scripts/vram_cleanup.py free` exists for exactly this.
- Keep the negative prompt identical *within* a pipeline. Changing it between runs turns the benchmark into prompt engineering.
- Do not compare a 6-step distilled model against a 30-step base model and call the difference "quality". The distilled model is there for iteration speed; the base model is the quality reference.
