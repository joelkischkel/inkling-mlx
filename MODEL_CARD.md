---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: VisualInference/Inkling-2-Mini-MLX-3bit
base_model_relation: quantized
library_name: mlx
language:
- en
tags:
- mlx
- mlx-vlm
- inkling2
- moe
- quantized
- apple-silicon
- tool-calling
- agents
---

# Inkling 2 Mini, all 128 experts, for a 16 GB Mac (MLX, 2-bit experts)

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab, Apache 2.0), re-quantized
from [VisualInference/Inkling-2-Mini-MLX-3bit](https://huggingface.co/VisualInference/Inkling-2-Mini-MLX-3bit) so that
the whole model, with all 128 experts, fits in the memory of a 16 GB Apple-silicon Mac:

* experts: 3-bit → 2-bit (group 64), a per-group least-squares fit instead of min/max
* text attention and lm_head: 8-bit → 4-bit (same fit)
* everything else unchanged from the 3-bit build; the speculative-decoding head (`mtp.safetensors`) is left out

9.2 GB of weights. Measured on an M1 MacBook Pro (16 GB), 5 experts per token (6 = +4 % speed cost for
slightly better quality; both pass the same tests):

| | Memory | Decode | Neutral-text perplexity | 30-question exact-answer eval |
|---|---|---|---|---|
| **this build** (in RAM) | ~9.4 GB | ~18.3 tok/s | 2.64 | 30/30 |
| 3-bit, experts streamed from the SSD | ~7.5 GB | ~7 tok/s | 2.21 | 30/30 |

Agent tests: 12/12 OpenAI tool-calling cases; 6/6 coding tasks through the pi harness.

## Use with plain mlx-vlm

No extra code needed; tested in a clean Python 3.13 venv with only mlx-vlm installed:

```bash
pip install mlx-vlm==0.8.1
python -m mlx_vlm.generate --model joelkischkel/Inkling-2-Mini-MLX-128E-e2-a4 \
  --prompt "Write a Python function that reverses a string." --max-tokens 300 --temperature 0
```

M1 16 GB, default settings: 12.3 tok/s decode, 9.4 GB peak memory. For an OpenAI-compatible API use
`python -m mlx_vlm.server --model joelkischkel/Inkling-2-Mini-MLX-128E-e2-a4`. The chat template's thinking effort
defaults to "high"; mlx-vlm 0.8.1 reads `reasoning_effort` only as a top-level request field (not inside
`chat_template_kwargs`), so send `"reasoning_effort": "low"` there for shorter thinking in agent use.

## Inkling app

The weights are made for the Inkling app, which adds custom Metal kernels (~+25 % decode on an M1: 14.5 stock → 18+
tok/s), long-context memory settings for 16 GB, prompt-cache fixes for agent harnesses and an OpenAI-compatible API on
`http://127.0.0.1:8090/v1`.
