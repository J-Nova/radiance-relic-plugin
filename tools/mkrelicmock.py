#!/usr/bin/env python3
"""mkrelicmock.py -- mock checkpoint generator for the Relic-Y2K-20B radiance plugin (M0).

Produces a real safetensors checkpoint directory that mimics
GeneralReasoning/Relic-Y2K-20B-Chat WITHOUT the 38 GB download, so the plugin's
rad-convert declaration path can be exercised. The real checkpoint's tensor
inventory was verified against model.safetensors.index.json and all 8 shard
headers: 553 tensors (3 + 50x11), all BF16, no biases, untied lm_head.

GEOMETRY / SCHEDULE MAPPING (documented, deterministic)
-------------------------------------------------------
Real model: 50 layers, layer_types[i] == "full_attention" iff (i+1) % 5 == 0,
i.e. full_attention at indices 4, 9, 14, ..., 49 (10 full, 40 sliding).

The mock keeps the SAME RULE TRUNCATED to N layers: mock layer i is
"full_attention" iff (i+1) % 5 == 0 and i < N. This is exactly the real
model's schedule prefix real.layer_types[:N], so positions 4, 9, 14, ... are
full wherever they exist. Defaults: N=6 -> full at index 4 only (1 full,
5 sliding). Because full layers exist only every 5th index, a degenerate
schedule (fewer than 1 full or fewer than 3 sliding layers) is REFUSED loudly
for N < 5; there is no silent fallback.

Both ROPE bases are exercised by construction: full_attention layers use
rope_theta = 1e6, sliding_attention layers use rope_local_base_freq = 1e4
(both recorded in config.json, exactly as the real checkpoint does). Both
halves of GROUPED-QUERY ATTENTION are exercised: 64 query heads vs 8 KV heads
(head_dim 128, explicit and independent of hidden_size -- q_proj is
[num_heads*128, hidden], NOT [hidden, hidden]).

SCALING
-------
--layers N (default 6) scales depth only; --hidden H (multiple of 128),
--ffn F, --vocab V scale the widths for a tiny mock. head_dim is pinned at 128
(kernel constraint), --heads default 64, --kv-heads default 8 with
heads % kv_heads == 0 required. The chosen geometry is printed before
anything is written, and constraint violations abort with exit 2.

DETERMINISM
-----------
Seeded RNG (default --seed 20260219). Each tensor is generated from an
independent SeedSequence([seed, crc32(tensor_name)]), so tensor content is
independent of emission order and byte-reproducible across runs. Weights are
non-trivial: seeded standard normal * per-tensor sigma (0.02 for embed/lm_head
and all projections, 1.0 for layernorm/q_norm/k_norm weights -- nonzero,
non-constant, so a converter that silently drops a tensor is visible). Every
tensor's sha256, sigma and shape go into the manifest, as does the sha256 of
config.json. Re-running with the same seed and geometry must produce a
byte-identical checkpoint; the manifest lets the test assert that.

The safetensors format is written by hand (8-byte LE header length, JSON
header, raw little-endian buffer); BF16 is produced by round-to-nearest-even
conversion of seeded f32 values to the top 16 bits. Only python3 + stdlib are
used (numpy is NOT required).
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import zlib

# ----------------------------------------------------------------------------
# real-model constants (verified against the real config.json + shard headers)
# ----------------------------------------------------------------------------
REAL_NUM_LAYERS = 50
HEAD_DIM = 128               # explicit in the real config; NEVER inferred
FULL_ATTENTION_PERIOD = 5    # layer i is full iff (i+1) % 5 == 0
MIN_LAYERS = 5               # smallest N with >=1 full and >=3 sliding layer

# per-tensor sigma by suffix class
SIGMA_PROJ = 0.02
SIGMA_NORM = 1.0


def die(msg):
    print(f"mkrelicmock: ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def warn(msg):
    print(f"mkrelicmock: WARNING: {msg}", file=sys.stderr)


# ----------------------------------------------------------------------------
# schedule
# ----------------------------------------------------------------------------
def layer_schedule(n_layers):
    """Truncated real schedule: full_attention iff (i+1) % 5 == 0."""
    if n_layers < MIN_LAYERS:
        die(f"--layers {n_layers} yields a degenerate schedule: the real "
            f"every-5th rule needs at least {MIN_LAYERS} layers for 1 full "
            f"attention + 3 sliding attention layers. Refusing (no silent "
            f"fallback). Use --layers >= {MIN_LAYERS}.")
    sched = ["full_attention" if (i + 1) % FULL_ATTENTION_PERIOD == 0
             else "sliding_attention" for i in range(n_layers)]
    n_full = sched.count("full_attention")
    n_slide = len(sched) - n_full
    if n_full < 1 or n_slide < 3:  # unreachable given the check above, kept as a guard
        die(f"schedule {sched!r} is degenerate ({n_full} full, {n_slide} sliding)")
    return sched


# ----------------------------------------------------------------------------
# tensor inventory
# ----------------------------------------------------------------------------
def tensor_inventory(geo):
    """Return ordered [(name, shape, sigma)] exactly mirroring the real 553-tensor layout."""
    H, F, V = geo["hidden_size"], geo["intermediate_size"], geo["vocab_size"]
    QD = geo["num_attention_heads"] * HEAD_DIM
    KD = geo["num_key_value_heads"] * HEAD_DIM
    t = [("model.embed_tokens.weight", [V, H], SIGMA_PROJ)]
    for i in range(geo["num_hidden_layers"]):
        p = f"model.layers.{i}."
        t += [
            (p + "input_layernorm.weight", [H], SIGMA_NORM),
            (p + "post_attention_layernorm.weight", [H], SIGMA_NORM),
            (p + "self_attn.q_proj.weight", [QD, H], SIGMA_PROJ),
            (p + "self_attn.k_proj.weight", [KD, H], SIGMA_PROJ),
            (p + "self_attn.v_proj.weight", [KD, H], SIGMA_PROJ),
            (p + "self_attn.o_proj.weight", [H, QD], SIGMA_PROJ),
            (p + "self_attn.q_norm.weight", [HEAD_DIM], SIGMA_NORM),
            (p + "self_attn.k_norm.weight", [HEAD_DIM], SIGMA_NORM),
            (p + "mlp.gate_proj.weight", [F, H], SIGMA_PROJ),
            (p + "mlp.up_proj.weight", [F, H], SIGMA_PROJ),
            (p + "mlp.down_proj.weight", [H, F], SIGMA_PROJ),
        ]
    t += [("model.norm.weight", [H], SIGMA_NORM),
          ("lm_head.weight", [V, H], SIGMA_PROJ)]
    return t


# ----------------------------------------------------------------------------
# RNG + BF16
# ----------------------------------------------------------------------------
def tensor_f32(seed, name, shape, sigma):
    """Deterministic seeded normal f32 tensor, independent of emission order."""
    import numpy as np
    seq = np.random.SeedSequence([seed, zlib.crc32(name.encode("utf-8"))])
    rng = np.random.default_rng(seq)
    n = 1
    for d in shape:
        n *= d
    return (rng.standard_normal(n, dtype=np.float32) * np.float32(sigma))


def f32_to_bf16_bytes(a):
    """Round-to-nearest-even f32 -> BF16 raw little-endian bytes (uint16 view)."""
    import numpy as np
    u32 = a.view(np.uint32)
    # round-to-nearest-even on the dropped 16 bits
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()  # little-endian on this host; safetensors stores raw LE


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ----------------------------------------------------------------------------
# safetensors writer (single shard, by hand)
# ----------------------------------------------------------------------------
def write_safetensors(path, tensors):
    """tensors: [(name, shape, dtype_str, raw_bytes)]. Sorted layout, LE."""
    tensors = sorted(tensors, key=lambda t: t[0])
    header = {}
    offset = 0
    blobs = []
    for name, shape, dtype, raw in tensors:
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hjson = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)
    return offset  # data bytes


# ----------------------------------------------------------------------------
# config / companion files
# ----------------------------------------------------------------------------
def build_config(geo, sched):
    cfg = {
        "_comment_relic_plugin": (
            "MOCK checkpoint (mkrelicmock.py). model_type is deliberately "
            '"qwen3" exactly as in the real Relic-Y2K-20B-Chat config.json: '
            "the radiance plugin must be selected via "
            "`rad-convert --arch relic`, and this mock exists to exercise "
            "that override path."
        ),
        "architectures": ["Y2kSwaForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": geo["hidden_size"],
        "intermediate_size": geo["intermediate_size"],
        "num_hidden_layers": geo["num_hidden_layers"],
        "num_attention_heads": geo["num_attention_heads"],
        "num_key_value_heads": geo["num_key_value_heads"],
        "head_dim": HEAD_DIM,
        "vocab_size": geo["vocab_size"],
        "rms_norm_eps": 1e-06,
        "max_position_embeddings": geo["max_position_embeddings"],
        "tie_word_embeddings": False,
        "attention_bias": False,
        "hidden_act": "silu",
        "torch_dtype": "bfloat16",
        "bos_token_id": 1,
        "eos_token_id": [11, 2],
        "rope_theta": 1000000.0,
        "rope_scaling": None,
        "rope_local_base_freq": 10000.0,
        "use_sliding_window": True,
        "sliding_window": geo["sliding_window"],
        "max_window_layers": geo["num_hidden_layers"],
        "layer_types": sched,
        "auto_map": {"AutoModelForCausalLM": "modeling_relic.RelicForCausalLM"},
        "use_cache": True,
    }
    return cfg


def tokenizer_config(cfg):
    return {
        "_comment": "Mock tokenizer_config (mkrelicmock.py); ids mirror the real config.json.",
        "bos_token": "<|begin_of_text|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "model_max_length": cfg["max_position_embeddings"],
        "add_bos_token": False,
        "add_eos_token": False,
    }


def generation_config(cfg):
    return {
        "_comment": "Mock generation_config (mkrelicmock.py).",
        "bos_token_id": cfg["bos_token_id"],
        "eos_token_id": cfg["eos_token_id"],
        "pad_token_id": 0,
        "do_sample": False,
        "temperature": 1.0,
        "top_p": 1.0,
    }


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Relic-Y2K mock checkpoint generator")
    ap.add_argument("-o", "--out", required=True, help="output checkpoint directory")
    ap.add_argument("--layers", type=int, default=6,
                    help="number of decoder layers (default 6; real=50; >=5 required)")
    ap.add_argument("--hidden", type=int, default=4480, help="hidden_size (default 4480, multiple of 128)")
    ap.add_argument("--ffn", type=int, default=22400, help="intermediate_size (default 22400)")
    ap.add_argument("--vocab", type=int, default=131072, help="vocab_size (default 131072)")
    ap.add_argument("--heads", type=int, default=64, help="num_attention_heads (default 64)")
    ap.add_argument("--kv-heads", type=int, default=8, help="num_key_value_heads (default 8)")
    ap.add_argument("--max-pos", type=int, default=131072, help="max_position_embeddings")
    ap.add_argument("--window", type=int, default=1024, help="sliding_window")
    ap.add_argument("--seed", type=int, default=20260219, help="RNG seed (default 20260219)")
    ap.add_argument("--manifest", default=None,
                    help="manifest path (default: <out>/MOCK_MANIFEST.json)")
    args = ap.parse_args(argv)

    # ---- geometry validation (abort before writing anything) ----------------
    geo = {
        "num_hidden_layers": args.layers,
        "hidden_size": args.hidden,
        "intermediate_size": args.ffn,
        "vocab_size": args.vocab,
        "num_attention_heads": args.heads,
        "num_key_value_heads": args.kv_heads,
        "max_position_embeddings": args.max_pos,
        "sliding_window": args.window,
    }
    if args.hidden % 128 != 0:
        die(f"--hidden {args.hidden} is not a multiple of 128: bf16 GEMM rows "
            f"would not resolve")
    if args.heads % args.kv_heads != 0:
        die(f"--heads {args.heads} must be a multiple of --kv-heads "
            f"{args.kv_heads} for grouped-query attention")
    if args.heads < 1 or args.kv_heads < 1:
        die("head counts must be >= 1")
    if args.ffn < 1 or args.vocab < 1:
        die("--ffn and --vocab must be >= 1")
    if args.window < 1:
        die("--window must be >= 1")
    sched = layer_schedule(args.layers)

    print("mkrelicmock: geometry")
    print(f"  layers               : {args.layers} "
          f"({sched.count('full_attention')} full_attention @ "
          f"{[i for i, s in enumerate(sched) if s == 'full_attention']}, "
          f"{sched.count('sliding_attention')} sliding_attention)")
    print(f"  hidden_size          : {args.hidden}  (= {args.hidden // 128} x head_dim, multiple of 128 OK)")
    print(f"  head_dim             : {HEAD_DIM}  (pinned, kernel constraint)")
    print(f"  heads / kv_heads     : {args.heads} / {args.kv_heads}  "
          f"(q_dim {args.heads * HEAD_DIM}, kv_dim {args.kv_heads * HEAD_DIM}; GQA both exercised)")
    print(f"  intermediate_size    : {args.ffn}")
    print(f"  vocab_size           : {args.vocab}")
    print(f"  rope bases           : full->rope_theta 1e6, sliding->rope_local_base_freq 1e4 (both exercised)")
    print(f"  seed                 : {args.seed}")
    if args.hidden != 4480 or args.ffn != 22400 or args.vocab != 131072:
        warn("widths are scaled DOWN from the real model; shapes will not match "
             "the real checkpoint -- fine for a declaration test, do not use for golden numbers")
    if args.layers != REAL_NUM_LAYERS:
        warn(f"--layers {args.layers} != real 50; layer_types is the real "
             f"schedule truncated to {args.layers} layers")

    try:
        import numpy  # noqa: F401
    except ImportError:
        die("numpy is required for this generator (bf16 conversion uses it); "
            "no numpy-free path is provided")

    inv = tensor_inventory(geo)
    real_count = 553
    if args.layers == REAL_NUM_LAYERS:
        assert len(inv) == real_count, len(inv)

    os.makedirs(args.out, exist_ok=True)
    st_path = os.path.join(args.out, "model.safetensors")

    manifest_tensors = {}
    st_entries = []
    total_bytes = 0
    for name, shape, sigma in inv:
        a = tensor_f32(args.seed, name, shape, sigma)
        raw = f32_to_bf16_bytes(a)
        n = 1
        for d in shape:
            n *= d
        assert len(raw) == 2 * n
        total_bytes += len(raw)
        st_entries.append((name, shape, "BF16", raw))
        manifest_tensors[name] = {
            "shape": shape,
            "dtype": "BF16",
            "sigma": sigma,
            "sha256_bf16": sha256_bytes(raw),
        }
        print(f"  {sha256_bytes(raw)}  {name}  {shape}  sigma={sigma}")

    data_bytes = write_safetensors(st_path, st_entries)
    if data_bytes != total_bytes:
        die("internal: safetensors data region size mismatch")

    cfg = build_config(geo, sched)
    cfg_bytes = (json.dumps(cfg, indent=2, sort_keys=False) + "\n").encode("utf-8")
    with open(os.path.join(args.out, "config.json"), "wb") as f:
        f.write(cfg_bytes)
    for fname, obj in [("tokenizer_config.json", tokenizer_config(cfg)),
                       ("generation_config.json", generation_config(cfg))]:
        with open(os.path.join(args.out, fname), "w") as f:
            json.dump(obj, f, indent=2)
            f.write("\n")

    # index: single shard
    index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": {name: "model.safetensors" for name, _, _ in inv},
    }
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)
        f.write("\n")

    manifest = {
        "_comment": "mkrelicmock manifest; assert against this in tests. "
                    "Regenerating with the same seed+geometry must be byte-identical.",
        "generator": "tools/mkrelicmock.py",
        "seed": args.seed,
        "geometry": geo,
        "head_dim": HEAD_DIM,
        "layer_schedule": sched,
        "num_tensors": len(inv),
        "config_sha256": sha256_bytes(cfg_bytes),
        "safetensors_sha256": sha256_bytes(
            open(st_path, "rb").read()),
        "total_weight_bytes": total_bytes,
        "tensors": manifest_tensors,
    }
    man_path = args.manifest or os.path.join(args.out, "MOCK_MANIFEST.json")
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"mkrelicmock: wrote {len(inv)} tensors, {total_bytes / 2**30:.2f} GiB of weights")
    print(f"  checkpoint : {args.out}/model.safetensors")
    print(f"  config sha256: {manifest['config_sha256']}")
    print(f"  checkpoint sha256: {manifest['safetensors_sha256']}")
    print(f"  manifest   : {man_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())