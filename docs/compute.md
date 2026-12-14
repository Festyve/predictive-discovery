# Which models should we pay for?

**Keep current cloud spending at zero.** The probe uses a hidden vector from a specific layer at the last prompt token. A text-only completion API cannot supply this input. A powerful black-box model could later test a separate question about proposal quality. Model size alone cannot repair a search space with very little room for improvement.

## What runs here

| Model | Precision | Role | Data source |
| --- | --- | --- | --- |
| SmolLM2-360M-Instruct | 6-bit | Early feasibility, second family | [MLX model](https://huggingface.co/mlx-community/SmolLM2-360M-Instruct-6bit) |
| Qwen2.5-0.5B-Instruct | 4-bit | Early feasibility, Qwen reference | [MLX model](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit) |
| Qwen2.5-7B-Instruct | 4-bit | Same-family replication with an untied output layer | [MLX model](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit) |

The experiment uses inference and a small CPU ridge regression. It does not update the model weights. A 16 GB Apple M4 loads the 4.28 GB 7B weights. Its first untuned QA batch took about 61 seconds, with substantial swap use on this particular machine. The rerun used batches of 16, a 96 MiB MLX cache and a temporary 4.36 GB MLX wired limit in the model process. That limit is confined to the process. No system-wide limit was changed.

The Mac scripts use MLX. The [PyTorch reference implementation](portable.md) has passed CPU tests on tiny weights. Full NVIDIA validation is pending. To validate the port, request [hidden states](https://huggingface.co/docs/transformers/en/main_classes/output), check that hidden-state index zero corresponds to the input embedding, extract the same pre-answer layer, and compare constrained logits against the reference. Keep the pinned prompt, seeds, masks and candidate order. Compare a reference overlap sample in 4-bit and BF16. Store only the evaluated layer and scalar diagnostics. Report the port separately whenever arithmetic or tokenization changes.

### Local resource measurements

The completed 7B QA loop used 66,563 prompt tokens and 21,600 decoded tokens in 1,503.3 seconds. The primary search loop sampled 6,912 model proposals, including temperature and steering controls, in 1,010.8 seconds. Together they took about 41.9 minutes of loop time. The separate 7B edit study took another 909.4 seconds for 9,984 paths. All three 7B loops total about 57.1 minutes. The largest MLX peak allocation reported across those runs was 5.20 GB, excluding other system memory. These measurements omit downloading, startup, the stopped first attempt and analysis. Some small-model checks overlapped with the run. They are observations on one Mac under load, unsuitable for extrapolating NVIDIA throughput.

## When a rental would answer a question

1. **Precision.** Compare [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) in BF16 with 4-bit on fixed prompts. This tests whether quantization changes either the error ranking or the downstream decision. Weight memory alone is roughly 15 GB in BF16. Budget extra for attention, scratch, logits and framework overhead.
2. **Family.** If the task has room to improve, use an independent, stronger family such as [Gemma 3 12B Instruct](https://huggingface.co/google/gemma-3-12b-it) on text prompts after checking its access terms. Match actual token choices and test its native prompt format. A 48 GB GPU is a planning option.
3. **Scale.** Only if the comparison remains informative, try [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct) as a within-family scaling check. BF16 weight storage alone is about 65 GB. Start with an 80 GB device and conservative batches. Confirm peak use before any sweep.
4. **Frontier comparison.** Compare output-only models on the same problems and verified objectives if the claim extends to black-box search. Log provider, immutable model ID where available, sampling settings, input/output counts, latency, retries and total cost. This is optional. Never equate the output-only and hidden-state interventions.

## Budget examples

On December 15, 2026, [Runpod's listed prices](https://www.runpod.io/pricing) included US$1.09 per GPU-hour for an L40S 48 GB and US$2.09 for an A100 PCIe 80 GB. These are examples, subject to availability and change. A hypothetical five hours would cost US$5.45 or US$10.45 for compute, before storage, idle time, transfer and taxes. There is no measured NVIDIA runtime here.

Before provisioning, benchmark the port locally on miniature weights and fix an approved spending cap. With authorization for a timed cloud trial, measure at least 10 representative settings including startup and evaluation. Estimate hours as setup hours plus settings times seconds per setting divided by 3,600. Add planned seeds, all policies, and a retry margin. Retain a hard stop. No cloud accounts, paid API calls, rental bookings or hosted workflow runs are part of the current experiment.
