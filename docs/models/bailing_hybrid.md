# BrackWhale `bailing_hybrid` (Ling-3.0-tiny / BrackWhale-Tiny)

Support for [`inclusionAI/Ling-3.0-tiny`](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (`bailing_hybrid`: 7.9B total / 1.3B active parameters, 131,072 context) and our **BrackWhale-Tiny (Preview)** speculative decoding runtimes on NVIDIA Blackwell (`sm_120`), built on top of [Basalt](https://github.com/jesdga95/basalt) (`7bb654014`, Basalt 0.10.0).

## Pre-Packed Weights (Hugging Face)

- **Preview speculative packs (`thestashthai/BrackWhale-Tiny-Preview`):**
  - `BrackWhale-Tiny-NVFP4-FP8-DFlash2-24M-Sel.basalt` (`5.08 GiB`) — 5-layer Lite DFlash 2 sidecar + rank-256 bilinear candidate selector (**recommended**, `0.450 ms` flat draft)
  - `BrackWhale-Tiny-NVFP4-FP8-Draft.basalt` (`7.43 GiB`) — 24-layer decoupled Pass-0 LoRA self-drafter + 2.72 GB `mmap` BWDN v1 donor lookup table
- **Standalone base packs (`thestashthai/Ling-3.0-tiny-NVFP4-Basalt`):**
  - `Ling-3.0-tiny-stock-NVFP4-FP8.basalt` — pure PTQ NVFP4-FP8 (BF16 KLD `0.0728`)
  - `Ling-3.0-tiny-healed-NVFP4-FP8.basalt` — 2M-token QAT-healed NVFP4-FP8 (BF16 KLD `0.0881`, Top-1 `87.59%` vs `Ling-3.0-flash`)

---

## Ling UBTree chain drafter

Build a new pack from the local healed target and an unpacked `inclusionAI/Ling-3.0-tiny-UBTree` checkpoint.
The converter uses CPU PyTorch, NumPy and safetensors. It checks the target against the Lite pack, ignoring
only the Lite descriptor and tensor index in its metadata. It copies every healed section, including `meta`,
byte for byte and adds `dflash2/meta` (version 2) and `dflash2/weights`. Add `--verify-only` to recheck an
existing output against all three inputs.

```sh
python3 tools/convert/pack_ling3_ubtree.py \
  --target Ling-3.0-tiny-healed-NVFP4-FP8.basalt \
  --lite BrackWhale-Tiny-NVFP4-FP8-DFlash2-24M-Sel.basalt \
  --checkpoint Ling-3.0-tiny-UBTree --output BrackWhale-Tiny-NVFP4-FP8-UBTree.basalt
bin/basalt --serve --model BrackWhale-Tiny-NVFP4-FP8-UBTree.basalt \
  --gpu 0 --kv nvfp4 --max-context 4096 --spec 16 --suffix-draft 0
```

UBTree uses one slot. `--spec 16` offers up to 15 tokens. `--spec 8` runs an eight-row
bidirectional block with seven masks. Smaller limits cap the offers within the next supported block size.
Use `--spec 0` for target-only decoding. Each step scores 64 candidates from the draft head against the
previous global token ID, starting with the anchor, then follows one greedy chain. The target verifies it.

The converter accepts `--prefix-window full` (the control), `4096` or `2048` and `--default-block 16` or `8`.
Omitting both preserves the full-prefix, 16-row pack. Pass the same choices to `--verify-only`.
The engine reads the pack's block default unless given `--spec`. All 15 depth scales remain available.

With a bounded window, the five draft layers use the entire committed prefix until it exceeds that
length, then only the most recent 4,096 or 2,048 positions. The whole bidirectional block is visible in
addition to those positions. Rotary positions stay absolute. The target still verifies against its full
context. Limiting the draft prefix can change how many proposals it accepts.

FP16 draft KV costs 40 KiB per cell. At 131,072 target positions the two bounded rings need 161.25 or
81.25 MiB including guard cells. Full prefix needs 5 GiB plus the guard. Check admission with
`--gpu-plan`. Prompt caching is disabled during UBTree drafting. A nonempty target-only checkpoint
lacks draft KV and requires replay of the prefix. The preview measurements below cover the older packs.

## Architecture

| Property | Value |
| --- | --- |
| Total / active parameters | `7.9B` / `1.3B` |
| Hidden width `H` / vocab `V` | `1536` / `157,184` |
| Layers | `24` (`18` KDA linear recurrent + `6` Gated MLA at layers `3, 7, 11, 15, 19, 23`) |
| FFN / MoE | Layer 0 dense SwiGLU (`I=4608`); layers 1–23 `128` routed experts (top-8 `noaux_tc` sigmoid, `I=512`) + `1` shared expert (`I=512`) |
| Max context | `131,072` (`--kv nvfp4`, `fp8`, or `fp16`) |
| Quantized container | `.basalt` v2: NVFP4 v6 routed experts (`3.91 GB`) + per-row FP8 E4M3FN dense trunk + BF16/F32 MLA, embeddings, norms, and routers |

---

## Summary of Changes vs Upstream Basalt (`7bb654014`)

Five commits on `ling3/bailing-hybrid` add the complete `bailing_hybrid` runtime and both speculative decoding paths (30 files, `+8,659 / -51` lines):

1. **`536351160` — Base `bailing_hybrid` Runtime, NVFP4 KV & Tensor-Core MLA**
   - Added `src/models/bailing_hybrid/{adapter.cpp,meta.hpp,pack.{hpp,cpp},model.{hpp,cpp},session.{hpp,cpp},bailing_hybrid.cmake}`.
   - Implemented KDA recurrent delta attention (`kernels/kda.{hpp,cu}`), Gated MLA with native `fp16`/`fp8`/`nvfp4` KV cache and tensor-core prefill/decode (`kernels/mla.{hpp,cu}`), and `noaux_tc` sigmoid MoE routing (`kernels/router_noaux.{hpp,cu}`).
   - Added the Ling BPE pre-tokenizer (`src/program/tokenizer/pretok_qwen35.cpp`, `unicode_flags.hpp`), registered `bailing_hybrid` in `cmake/model_libs.cmake`, `cmake/models.cmake`, `src/models/registry_table.cpp`, and `include/basalt/models/vram_reserve.hpp`.
   - Added `src/prefill/moe_fp4.cu` compatibility adjustment for `bailing_hybrid` expert prefill.

2. **`f4a67682a` — Batched Multi-Token Verify & Decoupled Self-Drafter**
   - Batched multi-token verify (`T = 1..9`, CUDA-graph captured per `T`) with **exact single-launch 18-layer KDA rollback** in `decode_kept`.
   - Unified BF16 `wgemm` dispatch for `w.b` & `w.gate` across all widths to guarantee exact bitwise invariance between `--spec 0` and `--spec N`.
   - Added decoupled Pass-0 LoRA self-drafter (`kernels/draft_ops.{hpp,cu}`): 1-step DMTP anchor + 7 parallel diffusion slots, `mmap` BWDN v1 2/3-gram donor lookup table (`2.72 GB` host RAM), vectorized multi-LoRA fusion, zero-copy KDA draft state, parallel SM argmax, and `SuffixDrafter` integration (`copy_drafts() = true`).
   - Added coherent 8-entry MoE tile route specialization in `src/kernels/cuda/moe_tile.cu`.

3. **`9745e7536` — Shared-KV Multi-Query MLA & 49K Draft Vocab Shortlist**
   - Added shared-KV multi-query split-K MLA decode (`Tokens=4` for `T=2..4`, `Tokens=5` for `T=5..9`) in `kernels/mla.cu` with empty-split skipping, cutting 128K KV L2 re-reads from `9×` to `2×`.
   - Added default `49,152`-token empirical draft vocabulary shortlist (`data/draft-vocab/bailing_hybrid-49k.txt`, gathered from `weights_.output` at load time, `0.388 → 0.124 ms`).
   - Enabled `--draft-log` and `--draft-vocab` flags for `bailing_hybrid` in `data/flags.toml` (regenerated `include/basalt/model/flag_table.inc`).

4. **`059ebb1d2` — Lite DFlash 2 Sidecar Drafter**
   - Added optional `dflash2/weights` (95-tensor schema, `106.85 MiB` FP8) support alongside full backward compatibility with base and self-draft packs.
   - Added `kernels/dflash2.{hpp,cu}` for post-FFN tap capture at layers `{3, 9, 15, 23}`, on-device `pos3` filling for graphed commits, and block initialization.
   - 5 dense GQA+SwiGLU layers (`H=1536`, `12Q/4KV×128`, `ff=3072`, NeoX half-split RoPE `theta=10000.0`) over a fixed `2080`-cell sliding-window FP16 KV ring (`20.3 MiB`, `O(1)` latency and VRAM through 128K, zero rollback required).
   - Entire 5-layer sidecar + 49K head + argmax + D2H copy runs inside a **single captured CUDA graph** (`0.395 ms` mean).

5. **`08a19110d` — Optional Rank-256 Bilinear Candidate Selector**
   - Extended `dflash2/weights` cleanly to accept 99-tensor selector packs (`sel_h` FP8 + BF16 `pred`/`succ`, GPU-resident `+153.9 MiB`, scratch `+102 KiB`) while preserving 95-tensor argmax packs unchanged.
   - Reuses upstream `basalt::kernels::row_logprobs` and `basalt::kernels::candidate_path` with `df2_remap_lp_ids` inside the same captured draft graph (`0.450 ms` total mean draft latency).

### File Map (vs `f0f3729f7`)

- **Model & kernels:** `src/models/bailing_hybrid/{adapter.cpp,bailing_hybrid.cmake,meta.hpp,model.{hpp,cpp},pack.{hpp,cpp},session.{hpp,cpp},kernels/{dflash2,draft_ops,kda,mla,router_noaux}.{hpp,cu}}`
- **Shared integration:** `cmake/{model_libs,models}.cmake`, `data/flags.toml`, `data/draft-vocab/bailing_hybrid-49k.txt`, `include/basalt/model/flag_table.inc`, `include/basalt/models/vram_reserve.hpp`, `src/kernels/cuda/moe_tile.cu`, `src/models/registry_table.cpp`, `src/prefill/moe_fp4.cu`, `src/program/tokenizer/{pretok_qwen35.cpp,unicode_flags.hpp}`

---

## RTX 5070 (12 GB) Benchmarks & Verification

Measured with `--kv nvfp4 --max-context 131072`:

| Metric | `llama.cpp` UDx-Q3 (f16 KV) | Basalt Raw (`--spec 0`) | Self-Draft (`--spec 9`) | **Lite DFlash 2 + Sel (24M, `--spec 8`)** |
| --- | ---: | ---: | ---: | ---: |
| **1K / 8K / 64K / 128K decode** | `224.3 / 218.7 / 190.8 / 166.3` | `399.3 / 386.5 / 337.5 / 296.7` | `485.4 / 486.9 / 377.9 / 318.3` | **`533.4 / 560.2 / 432.9 / 355.7 tok/s`** |
| **Code (`4×256` avg / peak)** | `~224` | `401.1` | `565.5` / `670.2` | **`828.5` / `927.2 tok/s`** |
| **Math (`4×256` avg / peak)** | `~224` | `401.6` | `550.6` | **`859.5` / `905.6`** *(Gate B `953.1`)* |
| **Prose (`4×256` avg / peak)** | `~224` | `401.4` | `404.5` | **`519.5` / `686.7 tok/s`** |
| **Prefill (`1K → 128K`)** | `10.2K → 2.9K` (`45.7 s`) | `21.8K → 6.6K` (`19.8 s`) | `22.4K → 6.6K` (`19.8 s`) | **`21.4K → 6.6K tok/s` (`19.9 s`)** |
| **128K VRAM / pack size** | `4,783 MiB` / `~4.3 GB` | `5,919 MiB` / `5.18 GB` | `6,097 MiB` / `7.98 GB` | **`6,333 MiB` (`6.18 GiB`) / `5.45 GB`** |
| **Mean draft latency** | — | — | `3.3–8.65 ms` | **`0.450 ms` flat** |

**Verification:**
- **25/25 Gate A/B zero AR drift** (`nvfp4`/`fp16` × `graph`/`nocap` × code/math/prose, plus base, self-draft, and 95-tensor DFlash 2 backward compatibility)
- **`43/64`** exact prefix match vs PyTorch healed oracle
- **Python vs CUDA draft parity:** `52/52` (`100%`) argmax, `83/86` (`96.5%`) 8M+Sel, `71/74` (`95.9%`) 24M+Sel
- **Compute Sanitizer:** `memcheck` 0 errors, `synccheck` 0 errors
- `tools/flags/gen.py --check` & `tools/check_model_layering.py` PASS

---

## Build & Run

```sh
cmake --preset release -DBASALT_MODELS=bailing_hybrid
cmake --build --preset release

# Recommended: Lite DFlash 2 + Rank-256 Bilinear Selector
bin/basalt --serve \
  --model BrackWhale-Tiny-NVFP4-FP8-DFlash2-24M-Sel.basalt \
  --gpu 0 --kv nvfp4 --max-context 131072 --spec 8 --suffix-draft 3

# Decoupled Self-Draft + Donor Table
bin/basalt --serve \
  --model BrackWhale-Tiny-NVFP4-FP8-Draft.basalt \
  --gpu 0 --kv nvfp4 --max-context 131072 --spec 9 --suffix-draft 3
```

---

## Serving several requests

With `--serve`, set `--max-running` to 2 through 16 for continuous batching.
The engine reads one prompt at a time and decodes one token per active request
in a shared window. Each slot has its own recurrent state, convolution history,
MLA cache and sampling counter. Idle slots can retain a prompt for continuation.
With two or more configured slots, the engine disables neural and suffix drafting
even when only one request is active. It ignores the pack's draft default and
explicit `--spec`, reserves no draft weights or draft KV, and keeps the target
KV pool and prompt cache available. Leave `--max-running` unset or set it to 1
for UBTree, Lite DFlash 2 or self-drafting. The single-slot plan includes draft
KV in the workspace alongside the target's separate cache allocation.

## Credits & License

- **Upstream Engine:** Built on [Basalt](https://github.com/jesdga95/basalt) by **Jesús Gulfo (`jesdga95`)** and contributors, including the `.basalt` v2 container, `wgemm`, `gqa_window_attn_segs`, `row_logprobs`, and `candidate_path` kernels (MIT License — see [LICENSE](../../LICENSE) and [THIRD_PARTY_LICENSES](../../THIRD_PARTY_LICENSES)).
- **Base Model:** [`inclusionAI/Ling-3.0-tiny`](https://huggingface.co/inclusionAI/Ling-3.0-tiny) (`bailing_hybrid` architecture and base weights, MIT License).
- **BrackWhale-Tiny:** `bailing_hybrid` runtime, NVFP4/FP8 packing, QAT healing, decoupled self-drafting, Lite DFlash 2 sidecar, and bilinear selector integration by **BrackWhale (`tyoung515-svg` / `thestashthai`)**.
