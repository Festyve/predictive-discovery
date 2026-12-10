# Optional PyTorch replication

The repository includes a reference implementation for the [upstream Qwen2.5-7B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) in BF16. Use it to test sensitivity to the inference backend and numerical precision. The measured primary study uses 4-bit MLX. No NVIDIA performance or upstream model results have been measured yet.

## Tested locally

The tests below use four tiny randomly initialized Qwen layers, a synthetic tokenizer and CPU execution. They compare the extracted vector with an explicit intermediate hidden state, check cached predictions, exercise the steering intervention, and confirm that both tasks use the original seed stream and parent ordering. These tests passed on an Apple M4 with PyTorch 2.9.1 and Transformers 4.57.6. They can run without a GPU or model download.

```sh
python3.11 -m venv .torch
.torch/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
.torch/bin/python -m unittest discover -s tests -p portable.py -v
```

## On a separately authorized device

Choose the PyTorch wheel appropriate to the device and driver. A full benchmark requires a CUDA device with BF16 support and a suitable host. The pinned checkpoint consists of four Safetensors shards. The manifest lists 15.24 GB of model and configuration files. Budget memory beyond the weights for KV caches, activations, temporary copies and the operating system. Download only after checking access terms, disk space and cost.

```sh
.torch/bin/python -m study.assets models --torch --fetch
.torch/bin/python -m study.portable models scratch/bf16-timing --benchmark --batch 4
```

No command here creates an instance or opens a cloud account. Inference is offline and verifies file hashes first. The benchmark times 180 QA prompts and ten representative settings. It produces timing metadata and logs the model and settings. The shorter run estimates resources and cannot support the paper's claims.

For a budget estimate, separate measured setup, QA, and search times. Multiply the 180-prompt time by 10 and the 10-setting time by 6.4. Include verification, download, evaluation, idle time, repeated seeds and storage. A short run at an hourly rate does not establish the total study price. Use a provider-level spending limit and termination policy only with the owner's approval.

## Optional full experiment

```sh
.torch/bin/python -m study.portable models scratch/bf16-run --batch 4
```

This writes a fresh folder, distinct from the reported MLX run. It captures the residual at the final prompt position after layer 21, applies the same PopQA matching rules, and uses the same constrained arithmetic sampler. It records runtime and peak allocated GPU memory. The two backends intentionally use different data types and caching strategies. Both reuse the small Qwen proposal seeds. The presence of identically named files does not make backend results exchangeable. Keep the BF16 directory separate and analyze any changes in QA label agreement, selection overlap and the final paired differences.

Before reporting an NVIDIA result, inspect the native tokenizer and chat template, validate a sample of decoded answers and formulas, rerun at another batch size, and compare extracted states to direct hidden-state outputs. No model-family generalization can be inferred from this within-Qwen comparison.
