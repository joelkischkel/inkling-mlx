# inkling-mlx

Runs [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with **all 128 experts** on a
16 GB Apple-silicon Mac, as an OpenAI-compatible API with a web chat. Built on mlx-vlm, plus custom Metal kernels
(checked against the stock code on every start), long-context memory settings for 16 GB and prompt-cache fixes for
agent harnesses. Source, Mac app and details: [github.com/joelkischkel/inkling-mlx](https://github.com/joelkischkel/inkling-mlx).

Measured on an M1 MacBook Pro, 16 GB: ~18 tok/s decode, ~9.4 GB memory; 12/12 tool-calling cases, 6/6 agent coding tasks.

## Install

```bash
uv tool install inkling-mlx     # or: pip install inkling-mlx  (Python 3.11+, Apple silicon, macOS 14+)
inkling setup                   # once: downloads the model (8.6 GB) to ~/InklingData
inkling serve                   # API on http://127.0.0.1:8090/v1, web chat on http://127.0.0.1:8090
```

## Commands

| | |
|---|---|
| `inkling setup` | download the model ([joelkischkel/Inkling-2-Mini-MLX-128E-e2-a4](https://huggingface.co/joelkischkel/Inkling-2-Mini-MLX-128E-e2-a4)) |
| `inkling serve` | API + web chat + live cockpit (`/cockpit`) |
| `inkling chat` | chat in the terminal (starts the server if needed) |
| `inkling stop` | stop the background server |
| `inkling check` | check this Mac and the settings (memory, versions, Docker, ...) |

Model id `inkling-2-mini` (any other name is mapped to it). No API key is checked, but clients need a non-empty one.
Quit big apps (Docker, browsers) before `serve`: it needs ~10.5 GB free. Data lives in `~/InklingData` (delete it to
uninstall the model).
