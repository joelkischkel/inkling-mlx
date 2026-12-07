# TODO — further speedups (agent use first)

Where time goes now (agent run 2026-12-02, 6/6 in 5.9 min): generating replies ~16 tok/s, reading new text
(tool results, files) ~80 tok/s, so a 10k-token file still takes ~2 min.

- [x] ~~Drop the per-layer attention bias table~~ — measured 2026-12-02, not worth it. Sliding layers already see
      only ~1,280 keys; the table only grows in the 8 global visits and holds a learned position bias for the
      nearest 1,024 tokens (so plain `causal` is wrong there). One global layer at 16k, 256 chunk: table 14 ms /
      0.13 GB, table + attention 62 ms / 0.33 GB, freed after the layer → removing it saves ~3 % reading at 16k.
      What really grows with chunk size is the whole-chunk graph: 512 chunks +1.1 GB peak (8k: 12.10 vs 10.99 GB,
      12k 12.45, 16k out of memory) for +9-12 % reading (90-94 vs 80 tok/s). Evaluating per layer cuts it ~0.9 GB
      but costs the same 10 %. On the 16 GB M1 next to the APC snapshots that's too tight → stays 256; goes into
      the next item for bigger Macs.
- [x] **Scale settings to the Mac** — done 2026-12-03: `memory_plan()` in `inkling.py` (check:
      `test_memory_plan.py`). M1 unchanged (256 / 1.5 GB / 3, verified on the running server). 7+ GB spare: 512 chunks,
      spare - 5 GB snapshots. Still to do on a real 24-64 GB Mac: run `long_ctx.py 512 8192 16384 32768` and the agent
      suite to confirm the 5 GB working space.
- [x] ~~**Matrix-unit expert kernel for prompt reading**~~ — measured 2026-12-03 (re-measured correctly
      2026-12-04 after the first probe was found launching 1/16 of its threads; see the instrumentation
      note in bench/ANALYSIS.md), not viable on this Mac: simdgroup_matrix multiply-accumulate is
      emulated on the M1's FMA pipeline with no hardware advantage — with a serial-dependency loop,
      mma runs at 0.81 TFLOPS vs 1.62 for plain FMA (bench/mma_smoke2.py), so its 8x-redundant compute
      would be strictly slower. Revisit only on a Mac whose GPU has real matrix cores.
- [x] **Expert-kernel unpack rewrite (done 2026-12-03)** — app/lowbit_kernel.py now shifts each word per
      sub-byte position and keeps x byte-interleaved in threadgroup memory: one aligned float4 read per
      (word, position), no per-word x re-scaling (was 16 muls/word at 2-bit); the fp32 dots stay bit-identical.
      Same isolated throughput (~19 ms/token, 38 GB/s) but +5-7 % end to end (genbench quick set, same-day A/B:
      18.5 vs 17.2 tok/s) — inside the real decode graph the lower ALU per kernel overlaps better with other
      work. Lesson: isolated kernel rate is not the metric that matters here.
      Also measured: a tuned batch-1 GEMV for the attention projections (app/gemv_kernel.py) beats
      mx.quantized_matmul on every isolated shape but is *slower* in the model at every granularity
      (stock 18.5 / qrg-only 18.1 / all three 17.1 tok/s; back-to-back identical calls keep weights L2-hot,
      one-shot in-model streaming does not) — default off, INKLING_GEMV switches it on for other Macs.
- [x] **Done 2026-12-03:** pi's system prompt ends with `<cwd>`; only proven-shared prefixes go to the SSD now
      (README, "Any client"). The first two sessions of a new system prompt still read it in full (needs two
      prompts to see what's shared; exact snapshots can't be cut shorter).
      **Why the first two agent tasks missed the system-prompt cache** (prompts 1596 / 1588 tokens, cached 0; from
      task 3 on, 1535 shared tokens hit). Probably the harness's opening prompt differs slightly. Saves ~20 s per new
      session. Related: that run wrote 8 different ~0.22 GB system-prompt snapshots to the SSD (one per session, so
      the prompts do differ), filling the 2 GB cap and evicting older ones; if the variable part is e.g. a path or
      date near the end, snapshotting at the last block both sessions share would fix both.
- [ ] **Reply generation (~16-18 tok/s)**: benchmarked 2026-12-03 with a real set (`bench/`, analysis in
      `bench/ANALYSIS.md`): baseline 17.8 tok/s (18.0 short ctx, 16.4 at 2k, 14.8 at 6k ctx). Dead ends measured:
      draft3 in RAM −22 % even with the fused kernels, kv8/kv4 no speed win at context, 8 experts −4 %,
      attention GEMV in-model (above), matrix-unit kernels (no hardware mma on the M1). Landed: the unpack
      rewrite (+5-7 % decode, above) and a per-step fused_decode.verify — its old 8-step compounded drift made
      the 0.1 threshold expert-count dependent (at 5 experts the same per-element ulp noise measured 0.111 vs
      0.012 at 6, silently dropping the expert kernel; bench/probe_k5.py).
      **5 experts/token shipped as the default 2026-12-04** (was 6): +5 % decode for +1.3 % decode
      perplexity; gates re-run at 5 — 30/30 QA, 12/12 tool-calling in 1.9 min, agent tasks see
      bench/ANALYSIS.md; `--experts 6` remains one flag away for the quality-first user.
      The expert matmul's memory access was deep-dived 2026-12-04 and is closed on this Mac: the kernel
      sits at ~42 of the ~47.6 GB/s DRAM stream ceiling in the model regime, and both restructures measured
      slower (chunked 64-B group spans lose to register pressure — 34.6 vs 44.0 GB/s; lanes/row 2 wins the
      slice in isolation, 44.0 vs 42.0, but loses ~1 % end to end, 17.59 vs 17.77 tok/s). What's genuinely
      left: hardware.
