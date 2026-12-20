"""Attach a Ling-3.0-tiny UBTree chain to a healed pack, preserving even its meta section.

Requires numpy, safetensors and CPU PyTorch. Recomputes all tensor bytes on verify.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

from checkpoint_qwen35 import ubtree_factors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_file as mf  # noqa: E402

V, H, Q, FF, R = 157184, 1536, 2048, 4608, 256
GEOMETRY = dict(version=2, layers=5, n_head=16, n_kv=16, head_dim=128, ff=FF, block_size=16,
                window=131072, rope_theta=6000000., rms_norm_eps=1e-6, mask_token_id=156892,
                tap_layers=[4, 8, 12, 16, 22], selector_rank=R, selector_top_k=64)
SECTION = "dflash2/weights"
INDEX = "dflash2/meta"
TYPES = {torch.float32: ("f32", 0), torch.bfloat16: ("bf16", 30), torch.float8_e4m3fn: ("fp8_e4m3", 47)}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def validate_config(config):
    contract = "flashflow_anchor_inclusive_v1"
    fields = dict(hidden_size=H, vocab_size=V, block_size=16, mask_token_id=156892,
                  num_hidden_layers=5, num_attention_heads=16, num_key_value_heads=16, head_dim=128,
                  intermediate_size=FF, use_sliding_window=False, hidden_act="silu", use_qk_norm=True,
                  partial_rotary_factor=1, attention_bias=False, rope_theta=6000000, rms_norm_eps=1e-6,
                  max_position_embeddings=131072, target_layer_ids=GEOMETRY["tap_layers"])
    df = dict(block_size=16, contract=contract, mask_token_id=156892, num_target_layers=24,
              target_layer_ids=GEOMETRY["tap_layers"])
    sel = dict(architecture="cp", token_factorizer="target_embedding_mlp", adds_unary_logits=True,
               depth_conditioning="unary_correction_two_scale", depth_condition_count=15,
               depth_scale_parameterization="exp_log_scale", hidden_projection_type="shared",
               rank=R, candidate_k=64, factorizer_hidden_width=512, target_embedding_dim=H)
    for obj, expected in [(config, fields), (config["dflash_config"], df), (config["ubtree_config"], sel)]:
        for name, value in expected.items():
            check(obj.get(name) == value, f"unsupported {name}, expected {value}")


def embedding(pack):
    meta = json.loads(pack.read("meta"))
    check(meta["arch"] == "bailing_hybrid" and "draft" not in meta and "dflash2" not in meta, "expected bare Ling")
    t = meta["tensors"]["token_embd"]
    path, start, size = pack.at("gguf")
    check(t["type"] == "bf16" and t["shape"] == [H, V] and t["bytes"] == H * V * 2
          and 0 <= t["offset"] <= size - t["bytes"], "invalid embedding")
    return np.memmap(path, mode="r", dtype="<u2", offset=start + t["offset"], shape=(V, H))


def tensors(checkpoint, source):
    validate_config(json.loads((checkpoint / "config.json").read_text()))
    state = load_file(str(checkpoint / "model.safetensors"), device="cpu")

    def read(key, *shape):
        x = state.pop(key)
        check(x.shape == shape and x.dtype in (torch.bfloat16, torch.float32) and torch.isfinite(x).all(), key)
        return x.float()

    def linear(dst, key, rows, cols):
        x = read(key + ".weight", rows, cols)
        scale = x.abs().amax(dim=1).clamp_min(1e-12) / 448.
        yield dst, (x / scale[:, None]).clamp(-448., 448.).to(torch.float8_e4m3fn)
        yield dst + ".scale", scale

    yield from linear("fc", "fc", H, 5 * H)
    for name in ("hidden_norm", "norm"):
        yield name, read(name + ".weight", H)
    for i in range(5):
        src, dst = f"layers.{i}.", f"blk.{i}."
        yield dst + "attn_norm", read(src + "input_layernorm.weight", H)
        yield dst + "ffn_norm", read(src + "post_attention_layernorm.weight", H)
        for op in "qk":
            yield dst + op + "_norm", read(src + f"self_attn.{op}_norm.weight", 128)
        for op in "qkvo":
            shape = (H, Q) if op == "o" else (Q, H)
            yield from linear(dst + "attn_" + op, src + f"self_attn.{op}_proj", *shape)
        for op in ("gate", "up", "down"):
            shape = (H, FF) if op == "down" else (FF, H)
            yield from linear(dst + "ffn_" + op, src + f"mlp.{op}_proj", *shape)
    yield from linear("sel_h", "ubtree_selector.hidden_projection", R, H)
    # The two 60-byte vectors precede the aligned tables so the section ends on a 16-byte boundary.
    for role in ("unary", "correction"):
        scales = read(f"ubtree_selector.depth_conditioner.{role}_log_scale", 15).exp()
        check((scales > 0).all(), role)
        yield f"selector.{role}_scale", scales
    for role, short in (("predecessor", "pred"), ("successor", "succ")):
        prefix = f"ubtree_selector.tied_token_factorizer.{role}_mlp."
        wi = read(prefix + "input_projection.weight", 512, H)
        wo = read(prefix + "output_projection.weight", R, 512)
        yield "selector." + short, torch.from_numpy(ubtree_factors(source, wi.numpy(), wo.numpy())).view(torch.bfloat16)
    check(not state, f"unexpected keys {list(state)}")


def sidecar(checkpoint, source, window, block):
    data, index = bytearray(), {}
    for key, x in tensors(checkpoint, source):
        name = "dflash2." + key
        check(name not in index and torch.isfinite(x.float()).all(), name)
        data.extend(bytes(-len(data) % 16))
        kind, code = TYPES[x.dtype]
        index[name] = dict(type=kind, type_id=code, shape=list(reversed(x.shape)), bytes=x.nbytes,
                           section=SECTION, offset=len(data))
        data.extend(x.contiguous().view(torch.uint8).numpy().tobytes())
    check(len(index) == 100 and len(data) % 16 == 0, "invalid sidecar")
    geometry = dict(GEOMETRY, window=window)
    if block != geometry["block_size"]:
        geometry["default_block"] = block
    return dict(dflash2=geometry, dflash2_tensors=index), data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "lite", "checkpoint", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--prefix-window", choices=("full", "4096", "2048"), default="full",
                    help="maximum committed positions visible to each draft block")
    ap.add_argument("--default-block", type=int, choices=(8, 16), default=16,
                    help="block width when the engine is started without --spec")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    window = GEOMETRY["window"] if args.prefix_window == "full" else int(args.prefix_window)
    base, lite = (mf.ModelFile(str(p)) for p in (args.target, args.lite))
    for name in base.names():
        check(base.verify(name) and lite.verify(name), f"bad source checksum {name}")
        if name == "meta":
            meta = json.loads(lite.read(name))
            del meta["dflash2"], meta["dflash2_tensors"]
            check(json.loads(base.read(name)) == meta, "Lite target metadata differs")
        else:
            check(base.sections[name][1:] == lite.sections[name][1:], f"Lite target differs {name}")
        print(name, base.sections[name][2].hex(), flush=True)
    source = embedding(base)
    if not args.verify_only:
        index, data = sidecar(args.checkpoint, source, window, args.default_block)
        with closing(mf.ModelWriter(str(args.output), exclusive=True)) as writer:
            for name in base.names():
                writer.add_file(name, *base.at(name))
            writer.add_bytes(SECTION, data)
            writer.add_bytes(INDEX, json.dumps(index, separators=(",", ":")).encode())
        del data
    pack = mf.ModelFile(str(args.output))
    check(set(pack.names()) == set(base.names()) | {SECTION, INDEX}, "unexpected sections")
    for name in pack.names():
        check(pack.verify(name), f"checksum mismatch {name}")
        if name in base.sections:
            check(pack.sections[name][1:] == base.sections[name][1:], f"changed target section {name}")
    index, data = sidecar(args.checkpoint, source, window, args.default_block)
    check(json.loads(pack.read(INDEX)) == index and pack.read(SECTION) == data, "sidecar recomputation mismatch")
    print(f"PASS {len(base.names())} identical target sections, 100 tensors, {len(data)} sidecar bytes",
          pack.sections[SECTION][2].hex())


if __name__ == "__main__":
    main()
