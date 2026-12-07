# Inkling — the full 128-expert Inkling-2-Mini on a 16 GB Mac

Runs **Inkling-2-Mini with all 128 experts** (12.8 GB of weights at 3-bit) on a 16 GB Apple-silicon Mac, either
fully in RAM at mixed precision (default once built) or with 3-bit experts streamed from the SSD (`--streamed`).
Measured on an M1 MacBook Pro (16 GB), 5 experts/token (6 = +4 % speed cost for slightly better quality;
both 30/30 on the 30-question eval, 12/12 tool-calling):

| | Memory | Speed | Neutral-text perplexity ↓ | 30-question eval |
|---|---|---|---|---|
| **In RAM** (e2-a4, default) | ~9.4–10 GB | ~18.3 tok/s | 2.64 | 30/30 |
| **Streamed** (`--streamed`, 5 GB cache) | ~7.5 GB | ~7 tok/s | 2.21 | 30/30 |
| 64-expert pruned GGUF (llama.cpp, fully in RAM) | 7.7 GB | 11 tok/s | 3.52 | 26/30 |

Pick in RAM for speed when ~10 GB is free (quit Docker and other big apps). Pick `--streamed` for the best quality or
when RAM is short.

## Install

```bash
uv tool install inkling-mlx                                  # from PyPI (or: pip install inkling-mlx)
uv tool install git+https://github.com/joelkischkel/inkling-mlx   # or the latest code from this repository
```

Needs Apple silicon, 16 GB+, macOS 14+, Python 3.11+. Or use the Mac app (below), which installs everything itself.
Paths like `app/…` below refer to this repository's root.

## Use

```bash
inkling setup       # once: download the in-RAM model (8.6 GB, joelkischkel/Inkling-2-Mini-MLX-128E-e2-a4 on Hugging Face)
                    # (INKLING_MODEL_REPO= : build it locally from the 3-bit model instead, ~15 min, ~24 GB free)
                    # (--streamed: prepare the SSD expert store instead; ~36 GB free while preparing)
inkling serve       # the engine: OpenAI-compatible API, cockpit and web chat on http://127.0.0.1:8090
                    # (in RAM if the in-RAM model is built, see below; --streamed for the SSD engine)
inkling chat        # terminal chat (starts the engine in the background if needed)
inkling stats       # cache hit rate, prefetch coverage, memory
inkling stop        # stop the background engine
inkling check       # compare this Mac + settings with the recommended setup (add the options you'd serve with)
```

`check` looks at: Apple silicon + 16 GB, the tested package versions (`requirements.txt`), Python environment and model
folder outside iCloud-synced folders, the in-RAM build, mode and experts per token (recommended: in RAM, 6), Docker,
free memory before a start (~10.5 GB in RAM, ~7.5 GB streamed), and pi's `maxTokens` (16384; 4096 cut agent replies).
Exit code 1 if something fails; `--json` for scripts. The Mac app runs it on launch and whenever a setting changes.

**Mac app (shareable):** `app/mac/build.sh` builds `~/Applications/Inkling.app` and `dist/Inkling.zip`. The app is
self-contained: the engine's Python files are inside it. On first launch it runs `bootstrap.sh`: uv 0.13.12 →
Python 3.13 → `requirements.txt` → `inkling setup` (downloads the in-RAM model, 8.6 GB; ~10 GB free disk). Everything goes to `~/InklingData` (delete it to uninstall). Then it starts the engine and every later
launch starts it right away ("Start on launch"). Tabs: **Connect** (base URL, key, model id, env vars, pi snippet,
copy buttons), Chat, Cockpit, Log (`~/InklingData/logs/inkling-serve.log`), Check (`inkling check`). Menu-bar icon.
Stop does the same as `inkling stop`. `open -n --env INKLING_DATA=/tmp/x ~/Applications/Inkling.app` tests a first run.
To share: send `dist/Inkling.zip`. It's ad-hoc signed, not notarized, so on first open macOS says "Apple could not
verify Inkling is free of malware". The recipient clicks Done, then System Settings → Privacy & Security → "Open
Anyway" (right-click → Open no longer bypasses this on macOS 15+), or runs
`xattr -dr com.apple.quarantine /Applications/Inkling.app`. Only Developer ID signing + notarization (paid Apple
Developer Program) removes the warning. Needs Apple silicon, 16 GB+, macOS 14+.

**Without the app (Python package):** `app/pyproject.toml` packages the same engine files as `inkling-mlx` with an
`inkling` command and the tested versions pinned. Build the wheel with `python -m build --wheel --outdir dist app` (then
delete `app/build` and `app/*.egg-info`) and share `dist/inkling_mlx-0.1.1-py3-none-any.whl` (~90 KB). The recipient runs
`uv tool install inkling_mlx-0.1.1-py3-none-any.whl` (or `pip install` it into a Python 3.11+ venv with pip 26 or newer: older pip fails on a dependency's version string, "Invalid version: 'stt'"), then `inkling setup`
and `inkling serve` as above. No macOS warning, because nothing is downloaded as an app. Tested 2026-12-07 in a clean venv:
check, serve (fused + expert kernel picked, 18 tok/s), API and stop all work. Bump `version` in pyproject.toml when the
engine changes.

| URL | What |
|---|---|
| `http://127.0.0.1:8090/v1` | OpenAI-compatible API: `/chat/completions` (streaming + non-streaming), `/completions`, `/responses`, `/models` |
| `http://127.0.0.1:8090/cockpit` | live monitoring: tokens/s, GPU utilization, RAM + swap, engine memory, SSD reads/writes, expert-cache hits, recent requests |
| `http://127.0.0.1:8090/` | web chat |

### OpenAI clients

Model id `inkling-2-mini` (any other name is mapped to it, so tools hard-wired to e.g. `gpt-4o` still work). No API
key is checked, but clients need a non-empty one:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="local")
r = client.chat.completions.create(model="inkling-2-mini", messages=[{"role": "user", "content": "Hi"}],
                                   extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}})
```

Thinking arrives separately as `reasoning_content`; `reasoning_effort` (`none` … `max`) sets how much the model thinks.
The engine listens on 127.0.0.1 only; `--host 0.0.0.0` exposes it on your network **without authentication**.

### Cockpit metrics (no sudo needed)

GPU utilization and GPU memory: `ioreg` (IOAccelerator) · RAM: `vm_stat` (active + wired + compressed) · swap:
`sysctl vm.swapusage` · disk read/write: `ioreg` IOBlockStorageDriver counters (whole Mac) · engine memory: MLX ·
tokens/s, expert reads, cache hits, prefetch: the fast expert store · per-request TTFT / prefill / decode speed:
mlx-vlm's `/metrics`. One sample per second, 10 minutes of history (`/cockpit/metrics` as JSON).

Options (all commands): `--streamed` SSD engine instead of the in-RAM model · `--cache-gb 5` (streamed) RAM for hot experts (3 = ~5.5 GB total, slower) · `--experts 5` experts per
token (5 = the tuned default: +5 % decode vs 6 for +1.3 % perplexity, both 30/30 + 12/12; 8 = the model's default, bit-identical output, ~4 % slower than 6) · `--draft N` speculative decoding with the model's
own draft head (default 3 streamed, 0 in RAM. Streamed: +7 % on average, +24 % on predictable text, −3 % worst case;
longer drafts are slower because every drafted token needs its own experts from the SSD. In RAM, drafts of 3 were
slower: 12.9–13.7 vs 14.8 tok/s) · `--no-prefetch` · `--kv-bits 8` quantize the KV cache of the full-attention layers
(8-bit: ~1.9× smaller live K/V, +0.15 % decode perplexity; 4-bit: ~3.6×, +0.46 %; checked against fp16 on start) ·
`--port 8090`. Send one request at a time: parallel requests need each other's experts and both slow to 1–3 tok/s.
Chat: `--effort low|medium|high` (thinking budget), `--hide-thinking`, `--temperature 0.6`.

Any OpenAI client works against the API; get the model id from `GET /inkling/stats` (`model` field).

### MiniCPM5-15B-A2.5B instead of Inkling

```bash
inkling setup   --model minicpm5   # once: gpustack's 4-bit MLX build (9.4 GB) -> lm_head + embeddings at 8-bit, 8.7 GB
inkling serve   --model minicpm5   # same API, cockpit and chat; model id "minicpm5-15b-a2.5b"
```

`INKLING_MODEL=minicpm5` makes it the default for every command (also for Inkling.app, which runs `inkling serve`).
One model at a time: each needs ~9 GB of the 16 GB M1's 12.7 GB GPU limit. mlx-vlm 0.8.1 has MiniCPM5's tool parser
but not the model, so `minicpm5.py` adds it (ported from open mlx-lm PR #2124) with a decode fast path (router and
combine as `route_kernels.py`'s Metal kernels, fused q/k/v and shared-expert matmuls), checked against the stock code
on every start. M1, 2026-12-07: ~25.5 tok/s through the API, perplexity 2.969 (gpustack build 2.970); 4-bit attention
(+20–24 % perplexity) and fewer than 16 experts (14: +3.5 %, 12: +9.4 %) were measured and rejected. `--experts`,
`--streamed`, `--draft` and `--kv-bits` are Inkling-only. Research scripts: `minicpm5/` (mlx-lm).

## In-RAM model (build once)

All 128 experts fit in RAM at 2-bit, with attention + lm_head moved from 8-bit to 4-bit. `./inkling setup` does this
(into `Inkling-2-Mini-MLX-128E-e2-a4.partial`, renamed when done). By hand, from the 3-bit download, ~15 min:

```bash
M=~/InklingData/models; P=.venv-mlx/bin/python
$P app/requant.py $M/Inkling-2-Mini-MLX-3bit $M/Inkling-2-Mini-MLX-128E-e2-a4 2 64 --mse    # experts -> 2-bit (fitted)
$P app/requant.py --resident $M/Inkling-2-Mini-MLX-128E-e2-a4 4                             # attention + lm_head -> 4-bit
```

Better quality, slower (hot32-a4: perplexity 2.50, 10.1 tok/s): before the `--resident` step, keep each layer's 32
most-used experts at 3-bit with
`$P app/mixed_experts.py $M/Inkling-2-Mini-MLX-3bit DIR stream/counts-128E.json 32`, and point `RESIDENT` in
`app/inkling.py` at that dir.

How each step changed things (perplexity / decode tok/s):

| Build | Perplexity | Speed | Peak memory |
|---|---|---|---|
| all experts 2-bit, plain `mx.quantize` | 2.78 | 11.4 | 9.95 GB |
| 2-bit with a per-group least-squares fit (`--mse`) | 2.61 | ~11 | 9.95 GB |
| + hot 32 experts per layer at 3-bit | 2.48 | 8.6 | 10.7 GB |
| + attention and lm_head at 4-bit (hot32-a4) | 2.50 | 10.1 | 10.15 GB |
| 2-bit fitted + attention and lm_head at 4-bit (**e2-a4**, default) | 2.64 | 14.8 | 9.4 GB |

Memory: the model takes 9.4 GB of the Mac's 12.7 GB GPU limit, so in RAM mode the prefix cache is capped at 0.75 GB
(`APC_MEMORY_MAX_GB`) and MLX's pool of freed buffers at 1 GB. Without the caps, an 8.9k-token agent conversation reached
12.46 GB and the next request failed with a Metal out-of-memory error. With them, the peak was 11.98 GB. Quit Docker
and other big apps; if it still runs out, use `--streamed`.

Agent tests in RAM (e2-a4): 12/12 tool-calling cases in 2.7 min (8.5 streamed). Agent tasks: 5/6 in the first run
(multi-file-rename hit the out-of-memory error, before the caps). Rerun of the long tasks with the caps: 2/3.
implement-spec failed there because the model used pi's whole 4096-token reply limit on thinking before writing the
file; it passed in the first run.
With the fused kernels (17.2 tok/s): 12/12 tool-calling cases in 2.6 min; agent tasks 5/6 in 23.4 min (was 22.1),
peak 12.35 GB, no memory errors. implement-spec failed the same way (4096-token thinking limit, file untouched).
A later implement-spec rerun passed (6.4 min, longest reply 3,564 tokens) and the next failed at the cap, both still
at 4096: the test runner uses its own pi config, `~/InklingData/pi/agent/models.json`, not `~/.pi`. Its `maxTokens` is
now 16384 as well. With it, implement-spec 3/3 (7.6, 10.5, 7.5 min), but the longest replies were 3,448 / 3,084 /
2,430 tokens, all under the old cap (the limit doesn't reach the model: neither the chat template nor mlx-vlm uses
it except as a cutoff). Today's tally for this task on e2-a4: 4 passes in 6 runs; every failure was a reply cut at
4096, which the new limit now lets continue.

Long conversations (agent sessions grow with every tool result): before the fixes in `inkling.py serve`, a session
ran out of GPU memory at ~10k tokens, a 30k-token request was rejected outright, about half the turns past ~5k tokens
re-read the whole conversation (70-90 s each at ~85 tok/s) and decode after a prefix-cache hit fell to ~12 tok/s.
Causes and fixes:
* Prompt chunks of 512 tokens build a per-layer attention-bias table that grows with the context (16k tokens failed
  even outside the server). 256-token chunks: peak at 8k tokens 12.10 -> 10.99 GB, 16k works (11.49 GB), prompt
  reading ~9 % slower (128: 10.42 GB but -21 %). `--prefill-step` sets it.
* On a cache hit mlx-vlm turned the model's own caches into generic batch caches, which copy all K/V on every token
  (3.6k tokens: 12.6 vs 15.6 tok/s; 14k: 10.2 vs 14.3). One request now keeps its own cache objects.
* mlx-vlm also budgets by macOS free + inactive RAM (0.5-1 GB here, the model is wired): cache saves were skipped at
  random and long requests rejected. Only its GPU working-set check is kept.
* A cache snapshot is 0.25 GB + ~33 KB per token; RAM budget 1.5 GB (was 0.75). Past ~15k tokens it no longer fits
  next to the model, so it goes to the SSD (`~/InklingData/models/apc-cache`, 2 GB cap) and is read back in under a
  second instead of re-reading the conversation (~4 min at 20k tokens). Only those snapshots are written to disk.
Replay of a growing 2.5k -> 24k-token chat: every turn reused the cache (~20 s per turn incl. 120 tokens of output),
decode 16.4 -> 12.9 tok/s, peak 12.19 GB, no errors. Agent tasks afterwards: **6/6 in 28.2 min**, largest prompt 15.6k
tokens, the only full prompt reads were each task's first turn, multi-file-rename 2.1 min (10.0 before), no failed
requests, decode never below 14.5 tok/s. What's left is reading new text: a tool result of ~10k tokens (a big file)
still takes ~2 min at ~78 tok/s.
Second full run on the same build: tool calls 12/12 (2.4 min), agent tasks 5/6 in 33.4 min, peak 11.91 GB, the other
five 1.1-2.6 min each. implement-spec hit the runner's 25-min timeout: one reply was 11,568 tokens (12.6 min) of
circling thinking ("Actually wait — ... hmm", ~35k characters re-deriving the spec), then the next was cut by the
timeout. A model-behaviour failure (long deliberation on this task), not a server one; the 4096 limit used to cut such
replies off instead.

Cause found the same evening: pi sends its reasoning effort ("low", see the pi config) as
`chat_template_kwargs.reasoning_effort`, and mlx-vlm 0.8.1 only reads `enable_thinking` from there, so the chat
template fell back to its default, **high**. Every agent run above thought at high effort. Same implement-spec prompt,
greedy, 3,000-token limit: nothing or pi's field 3,000 tokens (cut off, 186-199 s); top-level `reasoning_effort`
low 803 tokens, done, 47-54 s. `inkling serve` now copies that field to the top-level `reasoning_effort` when the client
doesn't set one. Results with the effort reaching the model:
* implement-spec 3x: 3/3 (2.7 / 4.9 / 2.2 min, longest reply 1,428 tokens), was 7.5-13.4 min or a timeout.
* All 6 agent tasks: **6/6 in 8.0 min** (was 28-33 min), 0.9-2.7 min each, no tool errors, longest reply 1,527 tokens,
  peak 11.25 GB. Tool calling 12/12 in 1.8 min (was 2.4).
* Temperature: pi sends none, so the server samples greedily (mlx-vlm default 0; the model's generation_config says
  1.0). At 1.0 the agent tasks were also 6/6 (9.7 min) and implement-spec 3/3, but tool calling dropped to 11/12 in
  both of two runs (`many_tools`: ticker "NVIDIA" instead of "NVDA"). Greedy stays the default.

Any client, not only pi: a new agent session starts with the same system prompt + tool definitions, which took ~20 s
to read every time. `inkling serve` now also snapshots the prompt up to the first user/model/tool message (found by
those role tokens, so independent of client and endpoint) and writes that small snapshot (~0.23 GB at 1.7k tokens) to
the SSD, so it survives restarts. Plain OpenAI client, new session, same system prompt, different question: 1,762 of
1,773 tokens reused, 0.6 s instead of 27 s, also right after a restart. A client that sends no reasoning effort gets
`low` (`--reasoning-effort`, `''` = template default high). Agent tasks: **6/6 in 5.9 min** (was 8.0), each session's
first prompt ~2 s instead of ~20 s from the third task on; tool calling 12/12 in 1.7 min.
Fix the next day: pi ends its system prompt with the session's folder (`<cwd>`), so that end-of-system-prompt snapshot
was new in every session, and writing each to the SSD (~0.22 GB per session) evicted the useful one. mlx-vlm also
snapshots where a prompt stops matching an earlier one; now only such a proven-shared prefix (and one another session
reused) goes to the SSD, once. Sessions 1 and 2 of a new system prompt read it in full, every later one (also after a
restart) reuses it: 1,760 tokens in 1.2 s instead of ~25 s. Agent tasks 6/6 in 7.8 and 6.5 min (task times vary with
how long the model thinks), only the first two (then one) first prompts read in full.

Prompt reading (profiled 2026-12-02, 256-token chunks at 2k context, 3.2 s per chunk = 80 tok/s): expert matmuls ~52 %,
attention ~35 % (4-bit projections ~0.7 s, SDPA 0.2 s, bias table 0.2 s), the rest ~13 %. MLX's expert gather runs at
0.70 TFLOPS here (dense 2-bit qmm 1.03, bf16 1.54) and has a ~10 ms floor per call: 128 tokens 10.3 ms, 256 tokens
11.5 ms, 2048 tokens 62 ms (1.05 TFLOPS), because each expert gets only ~12 of a chunk's routes. 2-bit and 4-bit
experts are equally fast. Tried: 512-token chunks +10 % (out of memory on long contexts), 1024 out of memory already
at 2k, `force_fused` SDPA no change, and a custom FMA expert kernel (one threadgroup per expert, weights unpacked
once per route batch): correct (0.2 % max error) but 16-18 ms vs 11.5, limited by threadgroup-memory loads (each x
value feeds only 1-2 rows). Only a matrix-unit (simdgroup 8x8) kernel that unpacks each expert tile once could beat
MLX here, estimated ~+15 % prompt reading; not done.
Attention bias table (checked the same night): only the 8 full-attention visits build one that grows with context
(sliding layers see ~1,280 keys); at 16k it's 14 ms and 0.13 GB per layer, freed right after, so dropping it would
gain ~3 %. The memory that limits chunk size is the whole chunk's graph: 512-token chunks read 90-94 tok/s (vs ~80)
but peak 1.1 GB higher (8k 12.10 GB, 12k 12.45, 16k out of memory, before APC snapshots), so 256 stays on 16 GB.

Custom expert kernel (`app/lowbit_kernel.py`, on in RAM mode): below 4 bits, MLX's `gather_qmm` on an M1 is limited
by unpacking work per weight (2/3/4-bit take ~25/30/30 ms per token for the same 6 experts). The custom Metal kernel
unpacks 4 values per mask, keeps `x` in threadgroup memory (byte-interleaved: one aligned float4 read per word, no
per-word re-scaling muls — 2026-12-03 rewrite) and handles 2 rows per lane. Expert matmuls go from
~26 to ~19 ms per token (~38 GB/s); the rewrite is greedy-token-identical to the old kernel and adds another
+5-7 % end to end (its lower ALU overlaps better with the rest of the decode graph; bench/ANALYSIS.md).
`python app/lowbit_kernel.py` checks it against `gather_qmm` and times it.

KV cache quantization (`app/kv_native.py`, `--kv-bits 8|4`, default off): stores the K/V of the 8 full-attention
layers as 8-bit (group 64) — the sliding layers keep their bounded cache, the last full layer stays fp16. The engine
already proved the case for it: kv8 halves the live K/V (the growing part of the 33 KB/token cache) at up to 32k-token
thinking budgets. mlx-vlm's built-in KV quantization crashes this model — its attention feeds raw float K/V through
banded relative-attention masks and sink rows, while both shipped quantized cache classes return packed tuples
(`kv_quant_check.py` at the repo root records the crash; even the unquantized batch path is broken for the loop
model, which is why `merge_single` keeps single requests on the model's own caches). The module adds the three
missing pieces: a quantizing `AttentionSinkKVCache` with float APC snapshots (dequantize on save, requantize on
restore), an attention wrapper that dequantizes for prefill, and a decode SDPA that unpacks the packed store
in-kernel — one threadgroup per KV head serving its 3 query heads from one pass (GQA sharing), split over up to
8 threadgroups at long contexts with a small log-sum-exp merge. Measured (e2-a4, M1):
quality — decode perplexity 2.3909 fp16 / 2.3946 kv8 (+0.15 %) / 2.4020 kv4 (+0.46 %); start-up check —
end-token KL vs fp16 0.015, kernel vs dequantize 0.009 (auto-fallback to fp16 caches if either breaks);
speed — short contexts free (69 ms/token both ways), 6k context 110 -> 114 ms/token, per full-attention layer at a
16k store 2.5 ms vs 5.8 dequantize and 1.7 fp16-native; memory — the live full-layer K/V halves (at 32k that is
~0.18 GB), APC snapshot sizes unchanged (they store dequantized fp16). `--kv-group` sets the group size,
`INKLING_KV_BITS` the default. Not covered: parallel requests (batch-cache merge) and streamed mode's speculative
drafts with quantized caches.

Fused decode (`app/fused_decode.py`, on in RAM mode): a stock decode step launches ~5,400 GPU kernels, most of them
tiny (dtype casts, RMSNorms, the loop controllers' small matmuls, attention-residual softmaxes). Custom Metal kernels
for the controllers, attention residuals, layer norms and the MoE router/combine, plus one quantized matmul for
q/r/gate, bring that to ~2,000. Decode goes from 14.5 to 16.9 tok/s without the expert kernel, 18+ with it
(200-token answers; the router kernels alone 16.8 -> 17.2 before the 2026-12-03 expert-kernel rewrite), greedy
tokens identical to stock for the first 60, decode-path perplexity 2.3048 vs 2.3036
(`eval/ppl_decode.py`, heldout, 1530 tokens). `python app/fused_decode.py` checks the kernels against the stock modules.
The same-day verify check compares each setup's per-step next-token distributions on a fresh prompt cache
(one step at a time, so bf16 drift cannot compound through the KV cache — with the old 8-step compounded
check the same kernel error measured KL 0.111 at 5 experts and 0.012 at 6, silently dropping the expert
kernel at `--experts 5`).

Where a token's ~61 ms go now (switching parts off one at a time): expert matmuls 22 ms, attention 21 ms (of which
~15 ms reading its 4-bit weights, SDPA ~5 ms), router/combine ~4 ms, lm_head ~7 ms, the rest ~7 ms. An M1 reads at
most ~52 GB/s (MLX's 4-bit matmul gets there); the 2-bit expert kernel gets ~35 GB/s because unpacking is the limit
(loads alone run at 52 GB/s). Tried on the expert kernel: fetching the next group during the math (kept: ~40 GB/s
in isolation, within noise in the model, 16.8 tok/s), gate+up+activation in one kernel (slower: 20.6 vs 18.9 ms),
bigger threadgroups or more rows per lane (slower), and a half-precision unpack (~43 GB/s alone, no gain in the
model, less exact). A Metal System Trace (`xctrace`) shows the GPU busy ~98% of each token, so what's left is GPU
work itself, not dispatch gaps; MLX's command-buffer size settings change nothing. The model
reads ~1.9 GB per token, so ~37 ms (27 tok/s) is the hardware floor at this size.
Fewer experts per token buys little now: 5 experts 17.4 tok/s (perplexity +1.3 %), 4 experts 17.7 tok/s (+4.2 %).

Speed is set by bytes read per token, not Python: a token takes ~9 ms of graph building and ~88 ms of GPU time, and
reads ~2.8 GB at ~32 GB/s (the M1 does ~55 GB/s on plain quantized reads). `mx.compile` on the MoE and controller
blocks gave only +1.7 %. The mixed layer runs every route through both the 3-bit and the 2-bit stack, which reads
the experts twice but needs no CPU sync. A per-layer split by stack produced the same tokens but was slower,
7.9 vs 8.6 tok/s.

## Other Macs

Built and tuned on the baseline: an M1 with 16 GB. Every Apple-silicon Mac supports the Metal features the custom
kernels use, and anything they don't handle (other shapes, batches, prompt processing) runs mlx-vlm's stock code.
On every start in RAM mode the app also checks itself on the Mac it runs on (`fused_decode.verify`, ~8 s): it decodes
a few tokens with stock code, with the fused kernels, and with fused + expert kernel, and keeps the fastest setup whose
next-token distributions match stock (KL mean < 0.02, max < 0.1). The server log says which one it chose, e.g.
`using fused + expert kernel on this Mac (per token: stock 86 ms, fused + expert kernel 71 ms (KL 0.012), ...)`.
So a different GPU or a newer mlx-vlm can't produce wrong answers or a slowdown from these kernels; at worst it runs
the stock code. Tested: a deliberately broken combine (KL 12) falls back to stock, a broken expert kernel (KL 14)
to fused only.

Install with the tested versions: `pip install -r app/requirements.txt` (mlx 0.32.5, mlx-vlm 0.8.1).
Speed follows memory bandwidth (a token reads ~1.9 GB), so newer Macs are faster without changes; with more RAM, a
3- or 4-bit build fits and is better (see "In-RAM model"). The expert kernel only covers 2- and 4-bit weights; a 3-bit
build uses MLX's own kernel for experts and keeps the other custom kernels.

Memory settings follow the Mac (`memory_plan` in `inkling.py`, in RAM only): GPU working-set limit minus the model's
weights = spare. Under 7 GB spare (16 GB Macs: 3.5) it stays at the measured 256-token prompt chunks, 1.5 GB of
conversation snapshots in RAM and 3 snapshot slots. With 7 GB or more: 512-token chunks (~10 % faster prompt reading,
~1.1 GB more at peak) and spare - 5 GB for snapshots (24 GB Mac ~3 GB, 64 GB Mac ~30 GB), one slot per 0.5 GB, so
several agent sessions keep their caches. Only the 16 GB values are measured; `--prefill-step` and
`APC_MEMORY_MAX_GB` / `APC_CHECKPOINT_ENTRIES` override them. Check: `python3 app/test_memory_plan.py`.

## How it works (streamed)

* **mlx-vlm** (0.8.1) runs the model, the OpenAI-compatible server and prefix caching (follow-up turns reuse the
  conversation's KV cache). Its `moe_offload` splits the experts out of the checkpoint.
* **`fast_store.py`** replaces mlx-vlm's expert cache for generation:
  * per-layer *slot arrays* that the matmul indexes directly (no copying of experts per token)
  * experts repacked so each is one contiguous 3.5 MB block → one SSD read per cache miss
  * **router prefetch**: while one layer computes, the next layer's router is applied to the current hidden state and
    its likely experts are read in background threads (covers ~60 % of misses)
  * 6 instead of 8 experts per token (measured cost: perplexity 2.19 → 2.21, still 30/30)
* Prompt processing still uses mlx-vlm's path (it touches most experts anyway).

Speed history on the same prompts (5 GB cache unless noted): mlx-vlm built-in offload 3.1 tok/s (3 GB) →
fast store 3.8 → + prefetch 5.8 → + 6 experts **7.1 tok/s**.

## Where the data lives (and SSD writes)

Model files go to `~/InklingData/models` (override with `INKLING_HOME`). Keep them **out of iCloud-synced folders**:
with "Desktop & Documents" in iCloud, the sync daemons rewrote ~25 MB/s while uploading the model files, which was
far more than the engine itself. "Optimize Mac Storage" could also offload model files and stall expert streaming.
The engine's own writes are minimal: the prefix cache stays in RAM; only the shared system-prompt snapshot (~0.2 GB,
once per new system prompt) and snapshots of conversations past ~15k tokens, which don't fit in RAM, go to the SSD (~0.8 GB per turn at that length, 2 GB cap; `APC_DISK_ENABLED=0` turns
it off, at ~4 min per turn of re-reading instead), and the cockpit's once-a-second polling isn't written to the access log. Expert streaming only
reads. Swap writes appear when RAM runs short; lower `--cache-gb` or close other apps. The cockpit's
"SSD writes" tile shows the whole Mac.

## Test set: coding and tool calling

```bash
.venv-mlx/bin/python eval/agent/tool_calls.py      # 12 OpenAI tool-calling cases against the engine (~9 min)
.venv-mlx/bin/python eval/agent/run_agent.py       # 6 agentic coding tasks through the pi harness (~40 min)
.venv-mlx/bin/python eval/agent/run_agent.py L --set agentic_tasks   # 10-task agentic coding/reasoning benchmark
                                                   # (eval/agent/AGENTIC_BENCH.md; checkers self-validated)
./eval/run_pipeline.sh                              # everything incl. cache/prefetch benchmarks (~1 h, stops pi use)
./bench/run_all.sh                                  # token-generation benchmark suite, in-RAM model (~25 min; bench/ANALYSIS.md)
```

Measured (128 experts, 6 experts/token, 5 GB cache): **12/12 tool-calling cases** (tool choice, enums, nested JSON,
parallel calls, using results, recovering from a tool error, multi-step plans, German) and **6/6 agent tasks**
(fix a bug, implement from a spec, multi-file rename, explore configs, extend a CLI, shell counting), ~3–18 min each.
Agent runs use pi in JSON mode inside `sandbox-exec` (writes only to the task folder, network only to the engine,
the hidden checkers in `eval/` unreadable). Add tasks in `eval/agent/tasks.py` (prompt, starting files, checker).

## Known limits

* Prompt processing is slow (in RAM ~75-90 tok/s, streamed ~7 tok/s; long pastes and big tool results take a
  while). Prefix caching makes follow-up turns cheap.
* Text only (the vision tower is loaded but untested here); no MTP speculative decoding (measured +4 % only, because
  drafted tokens need extra experts from the SSD).
* Speeds were measured with a warm macOS file cache; the first answers after a reboot are slower.
* Works around an mlx-vlm 0.8.1 bug (offloaded MoE + 2–8-token passes → `AttributeError: down_proj`).
