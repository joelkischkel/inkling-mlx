#!/usr/bin/env python3
"""Inkling-2-Mini (all 128 experts) on a 16 GB Apple-silicon Mac.

  inkling setup    download the model and build the in-RAM version (once; ~24 GB free disk while building)
  inkling serve    OpenAI-compatible API + web chat on http://127.0.0.1:8090
  inkling chat     chat in the terminal (starts the server if it isn't running)
  inkling stats    expert-cache statistics of the running server
  inkling stop     stop the background server
  inkling check    compare this Mac and the settings with the recommended setup

The heavy lifting is mlx-vlm (model, server, prefix caching). Two ways to run the model:
  in RAM (default when built, see app/README.md): e2-a4 = all experts 2-bit (least-squares fit), attention +
    lm_head 4-bit (requant.py); 14.8 tok/s, 9.4 GB, perplexity 2.64, 30/30 eval
  --streamed: 3-bit experts streamed from the SSD through the fast expert store (app/fast_store.py); ~7.5 tok/s,
    ~7.6 GB, perplexity 2.21, 30/30 eval
Both use 5 experts per token (measured vs 6: +5 % decode speed, +1.3 % decode perplexity; 30/30 QA,
12/12 tool-calling, 6/6 agent tasks at 5 — the 6-expert numbers were the same tests' reference).
"""
import argparse, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parent
# model data lives outside iCloud-synced folders (Desktop/Documents may be synced): iCloud uploading tens of GB
# caused ~25 MB/s of constant SSD writes, and offloaded ("Optimize Mac Storage") files would stall expert streaming
HOME = Path(os.environ.get("INKLING_HOME", Path.home() / "InklingData" / "models"))
REPO = "VisualInference/Inkling-2-Mini-MLX-3bit"
DOWNLOAD = HOME / "Inkling-2-Mini-MLX-3bit"
OFFLOAD = HOME / "Inkling-2-Mini-MLX-3bit-offload"
RESIDENT = HOME / "Inkling-2-Mini-MLX-128E-e2-a4"  # in-RAM build (app/README.md: "In-RAM model")
# the same build, uploaded (app/MODEL_CARD.md): setup downloads it instead of building. "" = always build locally
PREBUILT = os.environ.get("INKLING_MODEL_REPO", "joelkischkel/Inkling-2-Mini-MLX-128E-e2-a4")
MODEL_ID = "inkling-2-mini"  # what OpenAI clients see and send
# --model minicpm5: MiniCPM5-15B-A2.5B instead (app/minicpm5.py). One model at a time: each takes ~9 GB of the 16 GB
# M1's 12.7 GB GPU limit. gpustack's 4-bit build with lm_head + embeddings at 8-bit instead of BF16 (quant_head.py):
# 27 tok/s vs 24, 0.5 GB less, same perplexity (2.969 vs 2.970); 4-bit attention or fewer experts cost 3-24 %.
MINICPM_REPO = "gpustack/MiniCPM5-15B-A2.5B-MLX-4bit-dynamic"
MINICPM = HOME / "MiniCPM5-15B-A2.5B-4bit-dyn-h8"
MINICPM_ID = "minicpm5-15b-a2.5b"
sys.path.insert(0, str(APP))


# ---------------------------------------------------------------- setup
def setup(args):
    """In RAM (default): download the prebuilt e2-a4 (PREBUILT, 8.6 GB), or without one: download the 3-bit model ->
    e2-a4 build (requant.py) -> delete the download; ~24 GB free disk while building, 9.2 GB after.
    --streamed: download -> mlx-vlm offload repack -> expert-major packing. Done steps are skipped.
    --model minicpm5: download gpustack's build (9.4 GB) -> lm_head + embeddings to 8-bit (quant_head.py, unchanged
    shards hard-linked) -> delete the download; ~10 GB free disk, 8.7 GB after."""
    if args.model == "minicpm5":
        if (MINICPM / "config.json").exists():
            print(f"Already set up: {MINICPM}")
            return
        download, tmp = MINICPM.with_name(MINICPM.name + ".download"), MINICPM.with_name(MINICPM.name + ".partial")
        free = shutil.disk_usage(HOME.parent if HOME.parent.exists() else "/").free / 1e9
        if free < 11 and not download.exists():
            sys.exit(f"Need about 11 GB free disk for the model, have {free:.0f} GB.")
        HOME.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download
        print(f"1/2 Downloading {MINICPM_REPO} (9.4 GB) ...", flush=True)
        snapshot_download(MINICPM_REPO, local_dir=download, ignore_patterns=["*.md"])
        print("2/2 lm_head + embeddings to 8-bit ...", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run([sys.executable, str(APP / "quant_head.py"), str(download), str(tmp), "8", "64"], check=True)
        tmp.rename(MINICPM)
        shutil.rmtree(download)  # the build hard-links the unchanged shards, so they stay
        print(f"Done: {MINICPM}", flush=True)
        return
    if not args.streamed:
        if (RESIDENT / "config.json").exists():
            print(f"Already set up: {RESIDENT}")
            return
        tmp = RESIDENT.with_name(RESIDENT.name + ".partial")  # renamed when complete, so a half model is never served
        free = shutil.disk_usage(HOME.parent if HOME.parent.exists() else "/").free / 1e9
        need = 10 if PREBUILT else 11 if DOWNLOAD.exists() else 24
        if free < need:
            sys.exit(f"Need about {need} GB free disk for the model, have {free:.0f} GB.")
        HOME.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download
        if PREBUILT:  # resumes an interrupted download
            print(f"Downloading {PREBUILT} (8.6 GB) ...", flush=True)
            snapshot_download(PREBUILT, local_dir=tmp)
            tmp.rename(RESIDENT)
            print(f"Done: {RESIDENT}", flush=True)
            return
        if not (DOWNLOAD / "model.safetensors.index.json").exists():
            print(f"1/3 Downloading {REPO} (13.5 GB) ...", flush=True)
            snapshot_download(REPO, local_dir=DOWNLOAD, ignore_patterns=["*.md"])
        shutil.rmtree(tmp, ignore_errors=True)
        print("2/3 Re-quantizing experts to 2-bit (~15 min) ...", flush=True)
        subprocess.run([sys.executable, str(APP / "requant.py"), str(DOWNLOAD), str(tmp), "2", "64", "--mse"], check=True)
        print("3/3 Attention + lm_head to 4-bit ...", flush=True)
        subprocess.run([sys.executable, str(APP / "requant.py"), "--resident", str(tmp), "4"], check=True)
        tmp.rename(RESIDENT)
        if not OFFLOAD.exists():  # the streamed engine is built from the download; without it, it's 13.5 GB of nothing
            shutil.rmtree(DOWNLOAD)
        print(f"Done: {RESIDENT}", flush=True)
        return
    if (OFFLOAD / "experts_packed" / "layout.json").exists():
        print(f"Already set up: {OFFLOAD}")
        return
    free = shutil.disk_usage(HOME.parent if HOME.parent.exists() else "/").free / 1e9
    if free < 36 and not DOWNLOAD.exists():
        sys.exit(f"Need about 36 GB free disk to prepare the model, have {free:.0f} GB.")
    HOME.mkdir(parents=True, exist_ok=True)
    if not (DOWNLOAD / "model.safetensors.index.json").exists():
        print(f"1/3 Downloading {REPO} (13.5 GB) ...")
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, local_dir=DOWNLOAD, ignore_patterns=["*.md"])
    if not (OFFLOAD / "offload_index.json").exists():
        print("2/3 Splitting experts into a per-layer store (mlx-vlm moe_offload) ...")
        from mlx_vlm.moe_offload import repack
        repack(str(DOWNLOAD), str(OFFLOAD))
    print("3/3 Packing each expert into one contiguous block ...")
    import fast_store
    fast_store.repack_expert_major(str(OFFLOAD))
    mtp = OFFLOAD / "mtp.safetensors"  # draft head for speculative decoding (--draft); hard link, no extra disk
    if not mtp.exists() and (DOWNLOAD / "mtp.safetensors").exists():
        os.link(DOWNLOAD / "mtp.safetensors", mtp)
    print(f"Done: {OFFLOAD}\nKeep {DOWNLOAD} if you want to build the faster in-RAM model (app/README.md); else delete it (13.5 GB).")


# ---------------------------------------------------------------- serve
def memory_plan(working_set, model_bytes):
    """(prefill chunk, prefix-cache RAM in GB, cache entries) for the GPU memory left next to the in-RAM model.
    16 GB M1: 12.7 GB working set - 9.2 GB model = 3.5 GB spare -> 256 tokens, 1.5 GB, 3 entries (measured)."""
    spare = (working_set - model_bytes) / 1e9
    # 512-token chunks read ~10 % faster but peak ~1.1 GB higher (M1: 12.10 GB at 8k, out of memory at 16k)
    step = 512 if spare >= 7 else 256
    # ponytail: fixed working space for reading a long prompt (256: measured to 24k on the M1; 512: ~5 GB above the
    # model extrapolated to ~32k). Not measured on a bigger Mac; --prefill-step / APC_MEMORY_MAX_GB override it.
    apc_gb = max(1.5, round(spare - (2.0 if step == 256 else 5.0), 1))
    return step, apc_gb, max(3, int(apc_gb / 0.5))


def _model_dir(args):
    if args.model == "minicpm5":
        return MINICPM
    return OFFLOAD if args.streamed or not (RESIDENT / "config.json").exists() else RESIDENT


def serve(args):
    model_dir = _model_dir(args)
    minicpm = args.model == "minicpm5"
    if minicpm:
        if not (MINICPM / "config.json").exists():
            sys.exit("Model not prepared yet: run `inkling setup --model minicpm5` first.")
        import minicpm5
        minicpm5.register()  # mlx-vlm has MiniCPM5's tool parser but not the model
    if args.draft is None:  # in RAM, drafts cost more than they save (e2-a4: 12.9-13.7 vs 14.8 tok/s with drafts of 3)
        args.draft = 3 if model_dir == OFFLOAD else 0
    if model_dir == OFFLOAD and not (OFFLOAD / "experts_packed" / "layout.json").exists():
        sys.exit("Model not prepared yet: run `inkling setup` first.")
    step, apc_gb, entries = 256, None, 3  # streamed: the expert cache (--cache-gb) owns the spare memory
    if model_dir != OFFLOAD:
        import mlx.core as mx
        weights = sum(f.stat().st_size for f in model_dir.glob("*.safetensors") if f.name != "mtp.safetensors")
        step, apc_gb, entries = memory_plan(mx.device_info()["max_recommended_working_set_size"], weights)
    args.prefill_step = args.prefill_step or step
    os.environ.setdefault("APC_ENABLED", "1")  # reuse the KV cache for the shared start of a conversation
    # at least: latest conversation, its system prefix, one spare
    os.environ.setdefault("APC_CHECKPOINT_ENTRIES", str(entries))
    # prefix cache in RAM, SSD only as a fallback (see serve's patch below): writing every snapshot wore the SSD (~0.4 MB/s
    # while generating); past ~15k tokens a snapshot (~0.8 GB) no longer fits next to the model on a 16 GB Mac, and
    # re-reading the conversation took ~4 min a turn instead of reading the snapshot back in under a second.
    os.environ.setdefault("APC_DISK_ENABLED", "1")
    # mlx-vlm admits a prompt only if (free + inactive RAM) - reserve covers its prefill plan; its default reserve
    # (max(1 GB, working set / 10)) made pi's ~2k-token turns fail on a 16 GB Mac ("cannot fit the APC prefill memory
    # budget even alone"). The expert cache is pre-allocated, so a small reserve is enough.
    os.environ.setdefault("APC_MEMORY_RESERVE_GB", "0.25")
    if apc_gb:
        # in RAM the model alone is 9.2 GB of the 16 GB M1's 12.7 GB GPU limit. 0.75 GB here plus 512-token prefill
        # chunks ran out of GPU memory at ~10k tokens; with 256-token chunks (~1 GB less at peak) 1.5 GB holds a
        # snapshot up to ~15k tokens (0.25 GB + ~33 KB per token), longer ones go to the SSD. Bigger Macs: memory_plan.
        os.environ.setdefault("APC_MEMORY_MAX_GB", str(apc_gb))
    os.environ.setdefault("APC_DISK_MAX_GB", "2")
    os.environ.setdefault("APC_DISK_PATH", str(HOME / "apc-cache"))
    os.environ["PREFILL_STEP_SIZE"] = str(args.prefill_step)
    if args.draft:
        if (model_dir / "mtp.safetensors").exists():
            # draft head drafts `args.draft` tokens, the model checks them in one pass. Measured (5 GB, 6 experts):
            # block 3 +10 % (7.60 -> 8.39 tok/s), block 2 +5 %, block 4 +4 %, block 8 -19 % (each drafted token needs
            # its own experts from the SSD, so short blocks win). Output can differ slightly in wording from no-draft.
            os.environ["MLX_VLM_DRAFT_MODEL"] = str(model_dir)
            os.environ["MLX_VLM_DRAFT_BLOCK_SIZE"] = str(args.draft)
        else:
            print("[inkling] no mtp.safetensors next to the model: speculative drafts off (re-run `inkling setup`)", flush=True)
            args.draft = 0

    import fast_store
    import mixed_experts  # noqa: F401  patches mlx-vlm's load_model for dirs with hot_experts.json
    import mlx_vlm.utils as U

    state = {}
    original_load_model = U.load_model

    def load_model(model_path, lazy=False, **kw):  # every mlx-vlm load path goes through here
        offload = (Path(model_path) / "offload_index.json").exists()
        if offload and kw.get("expert_cache_gb") is None:  # the server passes None explicitly -> mlx-vlm would budget
            kw["expert_cache_gb"] = 0.2                     # ~8 GB for its own store; it only serves prompt processing now
        model = original_load_model(model_path, lazy=lazy, **kw)
        if offload:
            state["store"] = fast_store.enable(model, str(model_path), cache_gb=args.cache_gb,
                                               prefetch=not args.no_prefetch, experts_per_token=args.experts,
                                               learned_prefetch=dict(k_predict=args.learned) if args.learned else None)
            print(f"[inkling] fast expert store: {args.cache_gb} GB cache, "
                  f"{('learned prefetch top-%d' % args.learned if args.learned else 'prefetch') if not args.no_prefetch else 'no prefetch'}, "
                  f"{args.experts or 8} experts/token, " + (f"drafts of {args.draft}" if args.draft else "no drafts"), flush=True)
        elif minicpm:
            import mlx.core as mx
            mx.set_cache_limit(int(1e9))
            minicpm5.prepare(model)
            kernels = minicpm5.verify(model)  # Inkling's expert/attention kernels don't apply (4/6-bit, other layout)
            if args.kv_bits:
                kernels += "; --kv-bits is Inkling-only, fp16 caches"
            print(f"[inkling] in RAM: {Path(model_path).name}, {model.config.num_experts_per_tok} experts/token; {kernels}",
                  flush=True)
        else:
            import mlx.core as mx
            mx.set_cache_limit(int(1e9))  # freed MLX buffers kept for reuse: at most 1 GB, the rest goes back to macOS
            for _, m in model.named_modules():
                if type(m).__name__ == "SparseMoE":
                    m.top_k = args.experts or m.top_k
            # custom Metal kernels (M1: 14.0 -> 17.2 tok/s, same tokens). Checked on every start: kept only where they
            # match the stock code's logits and are faster on this Mac, so a newer Mac or library can't get wrong
            # answers or a slowdown from them.
            try:
                import lowbit_kernel, fused_decode
                lowbit_kernel.enable()
                fused_decode.enable(model)
                kernels = fused_decode.verify(model)
            except Exception as e:  # e.g. a newer mlx-vlm without the classes these patches replace
                import sys
                for mod in ("lowbit_kernel", "fused_decode", "gemv_kernel"):
                    if mod in sys.modules:
                        sys.modules[mod].ACTIVE = False
                kernels = f"custom kernels unavailable, using stock code ({type(e).__name__}: {e})"
            if args.kv_bits:
                try:
                    import kv_native
                    kv_native.enable(args.kv_bits, args.kv_group, model)
                    kernels += "; " + kv_native.verify(model)
                except Exception as e:
                    import kv_native
                    kv_native.ENABLED = False
                    kernels += f"; kv-bits unavailable, fp16 caches ({type(e).__name__}: {e})"
            print(f"[inkling] in RAM: {Path(model_path).name}, {args.experts or 8} experts/token, "
                  + (f"drafts of {args.draft}" if args.draft else "no drafts") + f"; {kernels}", flush=True)
        return model

    U.load_model = load_model

    import mlx_vlm.apc as apc
    merge_rows = apc._merge_and_release_cache_rows

    def merge_single(row_caches, prefix_lens, kv_quant_config=None):
        # A prefix-cache hit for one request: keep the model's own cache objects. mlx-vlm converts them to generic
        # batch caches, which copy the whole K/V on every decoded token here (12.6 vs 15.6 tok/s at 3.6k tokens,
        # 10 vs 14 at 12k).
        if len(row_caches) == 1 and kv_quant_config is None and isinstance(row_caches[0], list) and all(row_caches[0]):
            out = list(row_caches[0])
            row_caches[0][:] = [None] * len(out)
            return out, prefix_lens[0]
        return merge_rows(row_caches, prefix_lens, kv_quant_config=kv_quant_config)

    apc._merge_and_release_cache_rows = merge_single
    # mlx-vlm also budgets by macOS free + inactive RAM, which is only 0.5-1 GB here (the model's 9.2 GB is wired, the
    # rest is the system's and other apps'): it skipped prefix-cache saves at random and rejected 15k- and 30k-token
    # agent requests outright ("cannot fit the APC prefill memory budget"). Its GPU working-set check, the limit a
    # Metal out-of-memory actually comes from, stays in force.
    apc._free_ram_bytes = lambda: None
    save_snapshot = apc.DiskBlockStore.save_exact_cache

    # A new session from any client starts with the same system prompt + tool definitions but its own first message.
    # mlx-vlm keeps only whole-conversation snapshots, so every new session re-read that prefix (pi: ~1.6k tokens,
    # ~20 s). Also snapshot where the first user/model/tool message starts (mlx-vlm itself also snapshots where a
    # prompt stops matching earlier ones). A prefix snapshot goes to the SSD once it's known to be shared.
    try:
        added = {t["content"]: t["id"] for t in json.loads((model_dir / "tokenizer.json").read_text())["added_tokens"]}
    except (OSError, KeyError, ValueError):
        added = {}
    inkling_turns = ("<|message_user|>", "<|message_model|>", "<|message_tool|>")
    if all(t in added for t in inkling_turns):  # Inkling: every conversation message starts with its role token
        turn_tokens = {added[t] for t in inkling_turns}

        def message_starts(ids):  # where conversation messages (not the system prompt) begin
            return [i for i, t in enumerate(ids) if int(t) in turn_tokens]
    elif "<|im_start|>" in added:  # ChatML (MiniCPM5): <|im_start|> + role, and the system prompt is the "system" turn
        from tokenizers import Tokenizer
        im_start = added["<|im_start|>"]
        system = Tokenizer.from_file(str(model_dir / "tokenizer.json")).encode("system", add_special_tokens=False).ids

        def message_starts(ids):  # a trailing <|im_start|> without its role counts as a message (conservative)
            return [i for i, t in enumerate(ids)
                    if int(t) == im_start and [int(x) for x in ids[i + 1:i + 1 + len(system)]] != system]
    else:
        message_starts = None  # another chat format: no system-prefix snapshots

    def system_prefix_len(token_ids):
        starts = message_starts(token_ids) if message_starts else []
        return starts[0] if starts else 0

    import mlx_vlm.apc_coordinator as apc_coordinator
    checkpoint_lengths = apc_coordinator.APCCoordinator.checkpoint_lengths

    to_disk = set()  # snapshot keys known to be shared by two prompts and free of conversation messages

    def with_system_prefix(self, token_ids, media_token_ids, *, extra_hash=0, stable_prefix_len=0):
        lengths = checkpoint_lengths(self, token_ids, media_token_ids, extra_hash=extra_hash,
                                     stable_prefix_len=stable_prefix_len or system_prefix_len(token_ids))
        # Up to `shared` this prompt matches an earlier one, so a session-free prefix there is worth keeping on the SSD
        # (pi: the system prompt minus its last part, the session's folder). Waiting for a reuse is too late: a
        # multi-turn session evicts the snapshot from RAM before the next session starts.
        shared = self.manager.checkpoint_prefix_length(token_ids, extra_hash=extra_hash) if message_starts else 0
        for b in lengths:
            prefix = tuple(int(t) for t in token_ids[:b])
            if b <= shared and not message_starts(prefix):
                to_disk.add(apc._sequence_hash(prefix, extra_hash, self.manager.block_size))
        return lengths

    apc_coordinator.APCCoordinator.checkpoint_lengths = with_system_prefix

    def save_if_not_in_ram(self, cache_hash, token_ids, *a, synchronous=False, **kw):
        # mlx-vlm writes every snapshot to disk as well. Keep only its fallback (snapshot didn't fit in RAM, called
        # synchronously) and shared system prefixes.
        if synchronous or cache_hash in to_disk:
            to_disk.discard(cache_hash)
            return save_snapshot(self, cache_hash, token_ids, *a, synchronous=synchronous, **kw)
        return False

    apc.DiskBlockStore.save_exact_cache = save_if_not_in_ram
    lookup = apc.APCManager.lookup_exact_cache

    def persist_reused_prefix(self, token_ids, extra_hash=0, *a, **kw):
        # A system-prefix snapshot (no conversation message in it) another session just reused goes to the SSD too
        # (identical system prompts: the store above never sees them shared). Saving every new one wrote ~0.22 GB per
        # pi session for nothing (pi ends its system prompt with the session's folder) and evicted the useful one.
        cache, n = lookup(self, token_ids, extra_hash, *a, **kw)
        if n and message_starts and self.disk is not None:
            prefix = tuple(int(t) for t in token_ids[:n])
            key = apc._sequence_hash(prefix, extra_hash, self.block_size)
            entry = self._exact_cache.get(key)
            if entry is not None and key not in self.disk._exact_index and not message_starts(prefix):
                save_snapshot(self.disk, key, prefix, extra_hash, entry.prompt_cache)
        return cache, n

    apc.APCManager.lookup_exact_cache = persist_reused_prefix

    from fastapi.responses import HTMLResponse, JSONResponse
    from mlx_vlm.server import app
    import cockpit
    import threading
    server_app, anthropic_api = sys.modules["mlx_vlm.server.app"], sys.modules["mlx_vlm.server.anthropic"]
    from mlx_vlm.server.openai import _with_keepalives

    # mlx-vlm sends ": keepalive" every 15 s while chat-completions / responses streams wait for the first token, but
    # not on /v1/messages: Anthropic clients there sat silent through a long prefill (10k tokens ~2 min) and could time out.
    streaming_response = anthropic_api.StreamingResponse
    anthropic_api.StreamingResponse = lambda content, **kw: streaming_response(_with_keepalives(content), **kw)

    # Idle unload: after --idle-unload minutes without requests the model's ~9 GB go back to macOS; the next request
    # reloads it (~20 s incl. the kernel check). In-RAM prefix snapshots go with it, SSD ones stay.
    idle = {"busy": 0, "last": time.monotonic(), "unloaded": False}

    def unload_when_idle():
        import gc, mlx.core as mx
        while True:
            time.sleep(15)
            if idle["unloaded"] or idle["busy"] or time.monotonic() - idle["last"] < args.idle_unload * 60:
                continue
            with server_app._model_load_lock:  # a request arriving now waits for the lock, then reloads
                if idle["busy"] or not server_app.unload_model_sync():
                    continue
                idle["unloaded"] = True
            state.pop("store", None)  # --streamed: the expert store's RAM cache
            gc.collect(); mx.clear_cache()
            print(f"[inkling] idle {args.idle_unload:g} min: model unloaded "
                  f"({mx.get_active_memory() / 1e9:.1f} GB still active), reloads on the next request", flush=True)

    if args.idle_unload > 0:
        threading.Thread(target=unload_when_idle, daemon=True).start()

    # -- OpenAI-compatible engine: one model, short id. Any requested model name is mapped to the loaded one,
    #    so clients configured with "inkling-2-mini" (or anything) never make mlx-vlm fetch another model.
    class SingleModel:
        def __init__(self, inner):
            self.inner = inner

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http" and scope["method"] == "GET" and scope["path"] == "/health" and idle["unloaded"]:
                # idle-unloaded still means ready: `inkling chat` and Inkling.app would otherwise start a second server
                # or show "loading" forever
                body = json.dumps({"status": "healthy", "model_ready": True, "idle_unloaded": True}).encode()
                await send({"type": "http.response.start", "status": 200, "headers": [
                    (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
                return await send({"type": "http.response.body", "body": body})
            if scope["type"] == "http" and scope["method"] == "GET" and scope["path"] in ("/v1/models", "/models"):
                # answered here: mlx-vlm registers its own /v1/models (listing the whole HF cache) after startup
                body = json.dumps({"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local",
                                                               "created": 0, "root": str(model_dir)}]}).encode()
                await send({"type": "http.response.start", "status": 200, "headers": [
                    (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                    (b"access-control-allow-origin", b"*")]})
                return await send({"type": "http.response.body", "body": body})
            if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith(("/v1/", "/chat", "/completions", "/responses", "/messages")):
                return await self.inner(scope, receive, send)
            body, more = b"", True
            while more:
                msg = await receive(); body += msg.get("body", b""); more = msg.get("more_body", False)
            try:
                data = json.loads(body)
                if isinstance(data, dict) and "model" in data:
                    data["model"] = str(model_dir)
                    # pi (thinkingFormat "chat-template") sends the effort as chat_template_kwargs.reasoning_effort;
                    # mlx-vlm only reads enable_thinking from there, so the template fell back to "high": 3,000+ token
                    # thinking where "low" finishes in ~800 (implement-spec timed out on 11.6k-token replies)
                    kwargs = data.get("chat_template_kwargs")
                    if isinstance(kwargs, dict) and kwargs.get("reasoning_effort") is not None:
                        data.setdefault("reasoning_effort", kwargs["reasoning_effort"])
                    # a client that sends no effort at all would get the template's default, "high"
                    if args.reasoning_effort and data.get("reasoning_effort") is None and data.get("reasoning") is None:
                        data["reasoning_effort"] = args.reasoning_effort
                    body = json.dumps(data).encode()
                    scope = dict(scope, headers=[(k, v) for k, v in scope["headers"] if k != b"content-length"]
                                 + [(b"content-length", str(len(body)).encode())])
            except ValueError:
                pass  # not JSON (e.g. multipart audio): pass through unchanged
            sent = False

            async def replay():
                nonlocal sent
                if sent:
                    return await receive()
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}

            path_b, id_b = str(model_dir).encode(), MODEL_ID.encode()

            async def rename(msg):  # responses report the short model id instead of the internal path
                if msg["type"] == "http.response.start":  # length changes -> let the server use chunked encoding
                    msg = dict(msg, headers=[(k, v) for k, v in msg.get("headers", []) if k.lower() != b"content-length"])
                elif msg["type"] == "http.response.body" and path_b in msg.get("body", b""):
                    msg = dict(msg, body=msg["body"].replace(path_b, id_b))
                await send(msg)
            idle["busy"] += 1
            idle["unloaded"] = False  # this request reloads it
            try:
                return await self.inner(scope, replay, rename)
            finally:
                idle["busy"] -= 1
                idle["last"] = time.monotonic()

    app.add_middleware(SingleModel)
    cockpit.install(app, state, {"model_id": MODEL_ID, "model": model_dir.name, "cache_gb": args.cache_gb, "experts_per_token": 16 if minicpm else args.experts or 8,
                                 "prefetch": not args.no_prefetch, "learned": args.learned, "draft": args.draft, "endpoint": f"http://{args.host}:{args.port}/v1"})

    @app.get("/", include_in_schema=False)
    def web_chat():
        return HTMLResponse((APP / "webchat.html").read_text())

    @app.get("/inkling/stats")
    def stats():
        import mlx.core as mx
        s = state.get("store")
        return JSONResponse({"model": str(model_dir), "in_ram": model_dir != OFFLOAD, "store": s.stats() if s else None,
                             "active_memory_gb": round(mx.get_active_memory() / 1e9, 2),
                             "cache_memory_gb": round(mx.get_cache_memory() / 1e9, 2),
                             "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2)})

    import logging

    class QuietPolling(logging.Filter):  # the cockpit polls every second: don't log a line (and write the disk) each time
        def filter(self, record):
            return not any(p in record.getMessage() for p in ('"GET /cockpit/metrics', '"GET /metrics', '"GET /health'))

    logging.getLogger("uvicorn.access").addFilter(QuietPolling())

    base = f"http://{args.host}:{args.port}"
    print(f"[inkling] API: {base}/v1 (model '{MODEL_ID}')   cockpit: {base}/cockpit   chat: {base}/", flush=True)
    sys.argv = ["mlx_vlm.server", "--model", str(model_dir), "--host", args.host, "--port", str(args.port)]
    from mlx_vlm.server.cli import main
    main()


# ---------------------------------------------------------------- client helpers
def _url(args, path):
    return f"http://{args.host}:{args.port}{path}"


def _get(args, path, timeout=2):
    with urllib.request.urlopen(_url(args, path), timeout=timeout) as r:
        return json.load(r)


def _server_up(args):
    """Server answers AND the model has finished loading (/health answers earlier than that)."""
    try:
        return bool(_get(args, "/health").get("model_ready"))
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _ensure_server(args):
    if _server_up(args):
        return
    log = HOME.parent / "logs" / "inkling-serve.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Starting the server in the background (log: {log}) ...", flush=True)
    cmd = [sys.executable, str(APP / "inkling.py"), "serve", "--host", args.host, "--port", str(args.port),
           "--cache-gb", str(args.cache_gb)] + (["--experts", str(args.experts)] if args.experts else []) \
        + (["--no-prefetch"] if args.no_prefetch else []) + (["--learned", str(args.learned)] if args.learned else []) + (["--draft", str(args.draft)] if args.draft is not None else []) \
        + (["--streamed"] if args.streamed else []) + ["--model", args.model]
    subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(180):
        if _server_up(args):
            return
        time.sleep(1)
    sys.exit(f"Server did not come up; see {log}")


def _model_id(args):
    return MODEL_ID  # the engine maps any model name to its one loaded model


# ---------------------------------------------------------------- chat
DIM, RESET = "\033[2m", "\033[0m"


def chat(args):
    _ensure_server(args)
    model = _model_id(args)
    history = []
    name = "MiniCPM5-15B-A2.5B, in RAM" if args.model == "minicpm5" else \
        f"Inkling-2-Mini, 128 experts {'streamed' if _model_dir(args) == OFFLOAD else 'in RAM'}"
    print(f"{name}. Thinking effort: {args.effort}. Commands: /reset /stats /quit\n")
    while True:
        try:
            user = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); return
        if not user:
            continue
        if user in ("/quit", "/exit"):
            return
        if user == "/reset":
            history.clear(); print("(conversation cleared)\n"); continue
        if user == "/stats":
            print(json.dumps(_get(args, "/inkling/stats"), indent=1), "\n"); continue
        history.append({"role": "user", "content": user})
        body = {"model": model, "messages": history, "stream": True, "max_tokens": args.max_tokens,
                "temperature": args.temperature, "chat_template_kwargs": {"reasoning_effort": args.effort},
                "stream_options": {"include_usage": True}}
        req = urllib.request.Request(_url(args, "/v1/chat/completions"), json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        answer, thinking_open, t0, usage = "", False, time.time(), None
        print("inkling › ", end="", flush=True)
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                for raw in r:
                    line = raw.decode().strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    ev = json.loads(line[5:])
                    usage = ev.get("usage") or usage
                    for ch in ev.get("choices", []):
                        d = ch.get("delta", {})
                        think, text = d.get("reasoning_content") or d.get("reasoning"), d.get("content")
                        if think and args.show_thinking:
                            if not thinking_open:
                                print(DIM, end=""); thinking_open = True
                            print(think, end="", flush=True)
                        if text:
                            if thinking_open:
                                print(RESET + "\n", end=""); thinking_open = False
                            print(text, end="", flush=True); answer += text
        except KeyboardInterrupt:
            print(RESET + "\n(stopped)")
        except (urllib.error.URLError, OSError) as e:
            detail = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else str(e)
            print(RESET + f"\n[server error: {detail}]\n")
            history.pop()  # don't keep the unanswered question
            continue
        print(RESET)
        if usage:
            n = usage.get("completion_tokens", 0)
            print(f"{DIM}[{n} tokens, {n / max(time.time() - t0, 1e-6):.1f} tok/s incl. prompt]{RESET}")
        print()
        history.append({"role": "assistant", "content": answer})


def stats(args):
    if not _server_up(args):
        sys.exit("Server is not running (start it with `inkling serve`).")
    print(json.dumps(_get(args, "/inkling/stats"), indent=1))


def stop(args):
    """Stop a server started by `serve` or by `chat` (it keeps running in the background)."""
    out = subprocess.run(["pkill", "-f", f"{APP / 'inkling.py'} serve"], capture_output=True)
    print("Server stopped." if out.returncode == 0 else "No server was running.")


# ---------------------------------------------------------------- check
def check(args):
    """Compare this Mac and its settings with the recommended setup (app/README.md). Exit code 1 if anything fails."""
    import platform
    from importlib.metadata import version, PackageNotFoundError
    res = []

    def add(name, status, detail, fix=""):
        res.append({"name": name, "status": status, "detail": detail, "fix": fix})

    ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    add("Mac", "ok" if platform.machine() == "arm64" and ram >= 16 else "fail",
        f"{platform.machine()}, {ram:.0f} GB RAM", "needs Apple silicon with 16 GB or more")

    wrong = []
    for line in (APP / "requirements.txt").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            pkg, want = line.strip().split("==")
            try:
                have = version(pkg)
            except PackageNotFoundError:
                have = "missing"
            if have != want:
                wrong.append(f"{pkg} {have} (tested {want})")
    core = any(w.split()[0] in ("mlx", "mlx-metal", "mlx-vlm") for w in wrong)
    add("Python packages", "ok" if not wrong else "fail" if core else "warn",
        "; ".join(wrong) or "tested versions installed", f"{sys.executable} -m pip install -r {APP / 'requirements.txt'}")

    # iCloud ("Desktop & Documents") syncs these folders: it offloaded the venv once and rewrote model files at 25 MB/s
    synced = [Path.home() / d for d in ("Desktop", "Documents", "Library/Mobile Documents")]
    for name, p in (("Python environment", Path(sys.prefix).resolve()), ("Model folder", HOME.resolve())):
        bad = any(p.is_relative_to(s) for s in synced)
        add(name, "warn" if bad else "ok", str(p), "move it outside Desktop/Documents (iCloud may offload or re-upload it)" if bad else "")

    if args.model == "minicpm5":
        add("Model", "ok" if (MINICPM / "config.json").exists() else "fail", MINICPM.name, "./inkling setup --model minicpm5")
    elif (RESIDENT / "config.json").exists():
        add("In-RAM model", "ok", RESIDENT.name)
    elif (OFFLOAD / "experts_packed" / "layout.json").exists():
        add("In-RAM model", "warn", "not built: only the streamed engine (~7 tok/s instead of ~17)", "./inkling setup")
    else:
        add("Model", "fail", "not downloaded / built", "./inkling setup")

    streamed = args.model != "minicpm5" and (args.streamed or not (RESIDENT / "config.json").exists())
    if args.model != "minicpm5":  # MiniCPM5: always in RAM, its own 16 experts (fewer cost 3.5-57 % perplexity)
        add("Mode", "warn" if args.streamed and (RESIDENT / "config.json").exists() else "ok",
            "streamed (best quality, ~7 tok/s)" if streamed else "in RAM (~18 tok/s)",
            "In RAM is the recommended default; streamed only if RAM is short" if args.streamed else "")
        add("Experts per token", "ok" if args.experts == 5 else "warn", str(args.experts),
            "5 is recommended (+5 % decode vs 6 at +1.3 % perplexity, 30/30 + 12/12 at 5; "
            "8 = ~4 % slower than 6, bit-identical output)")

    docker = subprocess.run(["pgrep", "-f", "Docker.app/Contents/MacOS/"], capture_output=True).returncode == 0
    add("Docker", "warn" if docker else "ok", "running (uses ~8 GB)" if docker else "not running", "quit Docker Desktop")

    if _server_up(args):
        add("Free memory", "ok", "engine is running")
    else:
        try:
            import cockpit
            free, swap = ram - cockpit._ram(), cockpit._swap()
            need = 7.5 if streamed else 10.5  # engine peak: streamed ~7.5 GB, in RAM ~9.4 GB model + up to ~12 GB peak
            add("Free memory", "ok" if free >= need else "warn", f"{free:.1f} GB free (needs ~{need} GB), swap {swap:.1f} GB",
                "quit big apps (browsers, Docker, IDEs) before starting")
        except Exception as e:  # mlx missing: already reported above
            add("Free memory", "warn", f"could not measure ({e.__class__.__name__})")

    # pi's per-reply cap: replies cut at 4096 tokens caused every agent-task failure on 2026-12-02
    for cfg in (Path.home() / ".pi/agent/models.json", Path.home() / "InklingData/pi/agent/models.json"):
        try:
            models = json.loads(cfg.read_text())["providers"]["inkling-local"]["models"]
        except (OSError, KeyError, ValueError):
            continue
        low = [m.get("maxTokens", 0) for m in models if m.get("maxTokens", 0) < 16384]
        add(f"pi maxTokens ({cfg.parent.parent.name}/{cfg.parent.name})", "warn" if low else "ok",
            f"{low[0]}" if low else "16384 or more", "set maxTokens to 16384 in " + str(cfg) if low else "")

    if args.json:
        print(json.dumps(res))
    else:
        for r in res:
            print(f"{ {'ok': '✓', 'warn': '!', 'fail': '✗'}[r['status']] } {r['name']}: {r['detail']}"
                  + (f"\n    → {r['fix']}" if r["status"] != "ok" and r["fix"] else ""))
    sys.exit(1 if any(r["status"] == "fail" for r in res) else 0)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(prog="inkling", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "serve", "chat", "stats", "stop", "check"):
        p = sub.add_parser(name)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--model", choices=["inkling", "minicpm5"], default=os.environ.get("INKLING_MODEL", "inkling"),
                       help="inkling (default) or minicpm5 (MiniCPM5-15B-A2.5B); one at a time, each needs ~9 GB")
        p.add_argument("--port", type=int, default=8090)
        p.add_argument("--streamed", action="store_true", help="stream 3-bit experts from the SSD instead of the in-RAM build")
        p.add_argument("--cache-gb", type=float, default=5.0, help="--streamed: RAM for hot experts (default 5; 3 = less memory, slower)")
        p.add_argument("--experts", type=int, default=5, help="experts per token (model default 8; "
                                                                "5 = tuned default, 6 = slightly better quality, ~4 % slower)")
        p.add_argument("--no-prefetch", action="store_true", help="disable router-based expert prefetching")
        p.add_argument("--draft", type=int, default=None, metavar="N",
                       help="speculative decoding: draft N tokens per step with the model's own head "
                            "(default: 3 with --streamed, 0 = off in RAM)")
        p.add_argument("--learned", type=int, default=0, metavar="K",
                       help="online-learning prefetch predictor, prefetch top-K per pass (e.g. 8); default off")
        p.add_argument("--kv-bits", type=int, default=int(os.environ.get("INKLING_KV_BITS", "0")),
                       help="quantize the KV cache of the full-attention layers (8 or 4; 0 = off). Halves/quarters "
                            "the live K/V memory; quality checked on every start against fp16")
        p.add_argument("--kv-group", type=int, default=64, help="KV quantization group size (default 64)")
        if name == "serve":
            p.add_argument("--reasoning-effort", default="low",
                           help="reasoning effort for clients that don't send one (template default: high, which thinks "
                                "several times longer; agent tasks 6/6 in 8 min at low). '' = leave it to the template")
            p.add_argument("--idle-unload", type=float, default=float(os.environ.get("INKLING_IDLE_UNLOAD", "30")),
                           metavar="MIN", help="free the model's RAM after MIN idle minutes, reload on the next request "
                                               "(default 30; 0 = keep it loaded)")
            p.add_argument("--prefill-step", type=int, default=None,
                           help="prompt tokens per prefill chunk (default from GPU memory: 256 on 16 GB, 512 with 7+ GB "
                                "spare next to the model; 512 reads ~10%% faster but needs ~1.1 GB more)")
        if name == "check":
            p.add_argument("--json", action="store_true", help="machine-readable output (used by Inkling.app)")
        if name == "chat":
            p.add_argument("--effort", default="low", choices=["none", "minimal", "low", "medium", "high", "max"])
            p.add_argument("--temperature", type=float, default=0.6)
            p.add_argument("--max-tokens", type=int, default=4096)
            p.add_argument("--hide-thinking", dest="show_thinking", action="store_false")
    args = ap.parse_args()
    if args.model == "minicpm5":
        global MODEL_ID
        MODEL_ID = MINICPM_ID  # what clients see; the engine still maps any requested name to the loaded model
    {"setup": setup, "serve": serve, "chat": chat, "stats": stats, "stop": stop, "check": check}[args.cmd](args)


def cli():
    """Entry point of the pip-installed `inkling` command: re-run as the script, so the server's command line is
    `python …/inkling.py serve` like in the app, which is what `inkling stop` (pkill on that path) looks for."""
    os.execv(sys.executable, [sys.executable, str(APP / "inkling.py"), *sys.argv[1:]])


if __name__ == "__main__":
    main()
