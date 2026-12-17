# radiance-relic-plugin

An out-of-tree [radiance](https://codeberg.org/StillDeadcode/radiance) architecture plugin serving
**[GeneralReasoning/Relic-Y2K-20B-Chat](https://huggingface.co/GeneralReasoning/Relic-Y2K-20B-Chat)** —
a Qwen3-family dense 20B (`Y2kSwaForCausalLM`), bf16 weights, bf16 activations, TP2.

## Why this repo exists

Relic-Y2K-20B-Chat is Qwen3-shaped with a **Gemma-style local/global attention schedule and two RoPE
bases**:

| layer class | count | attention | RoPE base |
|---|---|---|---|
| `sliding_attention` | 40 of 50 | current token + previous 1023 | `rope_local_base_freq` = **1e4** |
| `full_attention` | 10 of 50 (every 5th: 4, 9, … 49) | whole prefix | `rope_theta` = **1e6** |

The model's own reference implementation says why that matters, and it is the whole reason this plugin
exists:

> Plain Qwen3 code would load these weights without error but give wrong outputs, because it applies
> one RoPE base to every layer.

There is no in-tree Qwen3-dense-chat plugin to reuse (`qwen3_embed` is embeddings/reranking only, and
its `("qwen3", "")` claim would win by load order), so the architecture is declared here.

## Layout

```
CMakeLists.txt                     top level: find_package(radiance) + rad_plugin_defaults()
arch/relic_bf16/relic_bf16.cpp     the plugin: declare() + step() + the exports
arch/relic_bf16/CMakeLists.txt     rad_add_plugin(relic_bf16 architectures SOURCES ...)
chat-templates/relic-chaty2k.jinja copied unmodified from the checkpoint
tools/mkrelicmock.py               tiny Relic-shaped mock checkpoint, no 38 GB download needed
docker/Dockerfile                  stock radiance image + the compiled .so
```

## Build

An out-of-tree repo has no access to radiance's build tree, so an **installed prefix** is the only seam.
The stock `stilldeadcode/radiance` image ships one at `/opt/radiance`:

```sh
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=/opt/radiance
ninja -C build -k 0
```

The module lands in `build/radiance_home/architectures/relic_bf16.so`.

**The ABI version and the layout fingerprint are pinned exactly** (`abi/rad_abi.h`,
`core/plugin/loader.cpp`), so build against the same radiance version that will serve it, and expect a
loud refusal rather than a wrong answer on a mismatch.

## Convert

The container's architecture id is derived from `config.json`'s `model_type`, which for this checkpoint
is `"qwen3"` — an id already claimed in-tree by `qwen3_embed`. So **`--arch relic` is mandatory**:

```sh
RADIANCE_HOME=$PWD/build/radiance_home:/opt/radiance/share/radiance \
  rad-convert /path/to/Relic-Y2K-20B-Chat \
    --arch relic \
    --chat-template chat-templates/relic-chaty2k.jinja \
    -o relic-y2k-20b-bf16.rad
```

No recipe and no `--set` flags: every one of the 553 checkpoint tensors is already bf16, and a weight no
recipe rule matches keeps the checkpoint's encoding.

**Consequence:** because the id is overridden at conversion time, Relic can only be served from a
converted `.rad` — never from the raw Hugging Face directory.

## Serve

```yaml
model: /path/to/relic-y2k-20b-bf16.rad
tp: 2
max-model-len: 131072
max-num-seqs: 4
kv-cache-dtype: i8
```

Weights are 37.92 GiB, so **18.96 GiB per TP2 rank** of a 31.86 GiB card, leaving ~12.9 GiB per card for
the KV pool. `max-num-seqs` starts at 4 for that reason; only the 10 full-attention layers grow per token,
because the 40 sliding layers are `RAD_KV_WINDOW` groups that recycle below the window.

## What makes this more than a config change

1. **Dual RoPE base.** `theta` is an op *parameter*, not a baked constant, and `AttnQ::declare` takes
   `const Geom&` — so the second base is a per-class `Geom` copy. No engine change, no new kernel.
2. **The schedule is read from `layer_types`**, never inferred from `max_window_layers` (which is 50 here
   and therefore says nothing). With no `layer_types` present the plugin falls back to the upstream
   every-5th rule *and says so on stderr*.
3. **`head_dim` 128 is asserted, not inferred.** The checkpoint declares it explicitly; `hidden/heads`
   would give 70 and that is wrong.
4. **Plain RMSNorm** — `wadd`/`wadd_qk` stay 0.0. A Gemma-style `(1+w)` would read the same weights and
   be wrong by the gain's offset.
5. **No `embed_scale`, no `query_pre_attn_scalar`**, attention scale `1/sqrt(head_dim)`.
6. **`lm_head` is untied** (`tie_word_embeddings: false`) and all 553 tensors are unfused.
7. **Two KV groups**, so 40 sliding layers do not pay 131072-context cost.

## Verify without the 38 GB checkpoint

```sh
python3 tools/mkrelicmock.py --layers 6 -o /tmp/relicmock     # tiny, both rope bases, both KV groups
```

Then convert the mock with the same `--arch relic` and check the declared graph. See `tests/oot.sh`.

## Limitations

- bf16 only. There is deliberately **no quantised leg**: plain IQ8R is structurally impossible for this
  model, because IQ8R takes one scale per 256 of K (`RAD_I8_GROUP_WIDE`) and Relic's `hidden_size` is
  4480 = 2^6·5·7, so `4480 % 256 = 128`. Six of the seven linear types are refused by
  `libr4d/r4d_quant_args.h`, and so is the activation trunk. An int8 leg would need either a
  K-tail-tolerant kernel or a zero-pad pre-pass.
- No speculative drafter (`RAD_ARCH_PROBE` reports `draft_depth = 0`).
- Context beyond 131072 is not supported: `rope_scaling` is `null` in the checkpoint and the plugin
  refuses a checkpoint that carries one.
