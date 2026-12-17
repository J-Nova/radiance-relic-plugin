/* relic_bf16 -- GeneralReasoning/Relic-Y2K-20B-Chat (Y2kSwaForCausalLM), bf16 weights and bf16
 * activations, out of tree.
 *
 *   rmsnorm -> q/k/v gemm -> per-head q/k rmsnorm -> rope -> kv_store -> attn_paged -> o gemm
 *   -> [all_reduce] -> residual add -> rmsnorm -> gate_up -> silu_mul -> down -> residual add
 *
 * The architecture is Qwen3-shaped (plain RMSNorm with no Gemma-style (1+w), per-head Qwen3 head
 * norms at head_dim, SwiGLU, GQA, no projection biases, no embed scaling) with ONE feature that
 * makes it unlike every stock Qwen3: a HYBRID attention schedule with TWO ROPE BASES.
 *
 *   - every 5th layer (4, 9, 14, ... 49) is `full_attention`, rotating at rope_theta      (1e6)
 *   - the other 40 layers are `sliding_attention`, window 1024, rotating at
 *     rope_local_base_freq                                                               (1e4)
 *
 * This is the whole point of the plugin, and the reason it exists rather than reusing an in-tree
 * Qwen3. The model's own reference implementation says so:
 *
 *   Plain Qwen3 code would load these weights without error but give wrong outputs, because it
 *   applies one RoPE base to every layer.
 *
 * The schedule is read from the checkpoint's explicit `layer_types` array, never inferred from
 * `max_window_layers` (which is 50 here and therefore says nothing).
 *
 * theta is an op PARAMETER, not a baked constant (arch/common/rad_arch.h decl_rope passes
 * RAD_F64("theta", g.theta)), and AttnQ::declare takes `const Geom&`, so the second base costs
 * nothing but a per-class Geom copy: no engine change, no new kernel.
 *
 * Structure follows arch/llama_fp8 (AttnQ + MlpQ, the dense bf16 pairing) with the schedule and
 * KV-group handling from arch/gptoss (the in-tree precedent for layer_types + RAD_KV_WINDOW).
 *
 * TP: query and KV heads split; every dim divides by 2 (64->32 q heads, 8->4 kv heads). The
 * checkpoint's 553 tensors are UNFUSED and separately named, and lm_head is NOT tied to the
 * embedding, so both are declared separately.
 *
 * NOTE the arch id: the checkpoint's config.json says "model_type": "qwen3", which the engine
 * turns into the id "qwen3" (core/format/checkpoint.cpp strips underscores from model_type) -- and
 * that id is already claimed in-tree by arch/qwen3_embed, whose ("qwen3", "") entry would win by
 * load order and serve a causal LM with a retrieval-shaped plugin. So this plugin claims its own
 * id and the container MUST be converted with `rad-convert --arch relic`. Consequence: Relic can
 * only be served from a converted .rad, never from the raw HuggingFace directory.
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>
#include "rad_abi_layout.h"

#include <cstdio>
#include <vector>

namespace relic_bf16 {
using namespace rad::arch;

struct Layer {
    bool   sliding = false;
    AttnQ  attn{};
    MlpQ   mlp{};
};

struct Model {
    Names  nm{};
    Geom   g{};
    /* The two rotation bases. Both are REQUIRED: a model with only one of them is not Relic. */
    double theta_sliding = 0.0, theta_full = 0.0;
    int64_t sliding = 1024;
    rad_kvgroup kv_full = 0, kv_win = 0;

    rad_buf    x = 0, h_out = 0, logits = 0, q = 0, k = 0, v = 0, gate_up = 0;
    /* Every ActQ needs its bf16 .x row declared by the MODEL, not by the block: for a bf16 model
     * QuantAct::declare is `if (g.w_bf16) return a.x ? RAD_OK : RAD_E_INVAL` (rad_linear.h), so a
     * missing .x is a hard RAD_E_INVAL out of NormQuant/QuantAct rather than a quiet no-op. */
    ActQ       h{}, attn{}, ffn{};

    rad_weight token = 0, final_norm = 0, lm_head = 0;
    rad_op     embed = 0, embed_ar = 0, final_rms = 0, gather = 0, logits_op = 0;
    std::vector<Layer> layers;
};

static Model g_model[MAX_SLOTS];

static int64_t meta_i(const RadModelMeta* meta, const char* a, const char* b, int64_t def) {
    int64_t v = meta_text_geti(meta, a, INT64_MIN);
    if (v == INT64_MIN && b) v = meta_text_geti(meta, b, INT64_MIN);
    return v == INT64_MIN ? def : v;
}

/* Geometry gate. Relic is one specific shape and every check here exists because getting it wrong
 * is SILENT -- the graph still builds, the ops still resolve, and the numbers are wrong. */
static int check_model(const RadModelMeta* meta, const Geom& g, Model& m) {
    m.theta_sliding = meta_text_getf(meta, "rope_local_base_freq", 0.0);
    m.theta_full    = meta_text_getf(meta, "rope_theta", 0.0);
    m.sliding       = meta_i(meta, "sliding_window", "relic.sliding_window", 1024);

    if (!(m.theta_sliding > 0.0) || !(m.theta_full > 0.0)) {
        fprintf(stderr, "radiance: relic: rope_local_base_freq (%g) and rope_theta (%g) are both "
                        "required: its sliding layers rotate at the local base and its full "
                        "attention layers at the global one\n",
                m.theta_sliding, m.theta_full);
        return RAD_E_UNSUPPORTED;
    }
    /* head_dim 128 is EXPLICIT in the checkpoint and independent of hidden_size: 4480/64 = 70, so
     * any inferred head_dim is wrong. geom_from prefers the meta's head_dim when present, but this
     * is the one number the attention kernels are compiled around, so it is asserted, not assumed. */
    if (g.head_dim != 128) {
        fprintf(stderr, "radiance: relic: head_dim %lld, and Relic's attention is compiled for "
                        "128 (its config declares head_dim explicitly -- hidden/heads would give "
                        "%lld and that is NOT it)\n",
                (long long)g.head_dim, (long long)(g.n_head ? g.n_embd / g.n_head : 0));
        return RAD_E_UNSUPPORTED;
    }
    if (g.n_embd <= 0 || (g.n_embd % 64) != 0 || g.n_ff_all <= 0 || (g.n_ff_all % 64) != 0 ||
        m.sliding <= 0) {
        fprintf(stderr, "radiance: relic: unsupported geometry (%lldL, hidden %lld, ff %lld, "
                        "%lld/%lld heads x %lld, sliding %lld)\n",
                (long long)g.n_layer, (long long)g.n_embd, (long long)g.n_ff_all,
                (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
                (long long)m.sliding);
        return RAD_E_UNSUPPORTED;
    }
    /* TP: heads split, so the KV head count must divide the world (or the world the KV heads). */
    if (g.world > g.n_head_kv_all || (g.n_head_kv_all % g.world) != 0 ||
        (g.n_head_all % g.world) != 0) {
        fprintf(stderr, "radiance: relic: world_size %d must divide n_head (%lld) and n_head_kv "
                        "(%lld)\n",
                g.world, (long long)g.n_head_all, (long long)g.n_head_kv_all);
        return RAD_E_UNSUPPORTED;
    }
    /* Relic has no query_pre_attn_scalar, no embed scaling and no rope scaling. If a future
     * checkpoint adds one, this plugin would silently mis-scale rather than fail. */
    if (g.yarn.factor != 0.0f) {
        fprintf(stderr, "radiance: relic: this checkpoint must not carry rope_scaling (Relic "
                        "trains at its native bases); got yarn factor %g\n", (double)g.yarn.factor);
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);

    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16, /*arch_splits_ff=*/false));
    Geom&  g  = m.g;
    Names& nm = m.nm;
    RAD_ARCH_TRY(check_model(meta, g, m));

    /* geom_from does NOT set this -- every bf16 model sets it itself (arch/deepseek41.cpp:985,
     * arch/qwen3_embed/qwen3_embed.cpp:78). Without it Geom::w_bf16 stays false and the blocks take
     * the E4M3 path: they then demand code/scale planes this plugin never declares and fail with a
     * bare RAD_E_INVAL out of GateQuant::declare, which reports nothing. */
    g.w_bf16 = true;

    if (ctx->kv_dtype != RAD_DT_INVALID && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_I8) {
        fprintf(stderr, "radiance: relic serves a bf16 or an int8 KV cache, not %s\n",
                rad_dtype_name((uint32_t)ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }

    /* --- The schedule. The explicit layer_types array governs; max_window_layers is inert. --- */
    std::vector<int> is_sliding;
    if (const char* lt = meta_text_gets(meta, "layer_types", nullptr)) {
        RAD_ARCH_TRY(parse_layer_kinds("relic", lt, {"sliding_attention"}, "full_attention",
                                       &is_sliding));
        if ((int64_t)is_sliding.size() != g.n_layer) {
            fprintf(stderr, "radiance: relic: layer_types names %zu layers for %lld\n",
                    is_sliding.size(), (long long)g.n_layer);
            return RAD_E_UNSUPPORTED;
        }
    } else {
        /* No array: fall back to the checkpoint's stated every-5th rule, and say so. Guessing a
         * schedule is how a hybrid model goes wrong silently, so this path is loud. */
        fprintf(stderr, "radiance: relic: no layer_types in the meta; assuming the upstream "
                        "every-5th rule (full attention at 4, 9, ...)\n");
        is_sliding.resize((size_t)g.n_layer);
        for (int64_t l = 0; l < g.n_layer; ++l)
            is_sliding[(size_t)l] = ((l % 5) == 4) ? 0 : 1;
    }

    /* --- Two KV groups: the 40 sliding layers only keep a window, the 10 full ones grow. --- */
    RadKVGroupDecl kd{};
    kd.kind      = RAD_KV_FULL;
    kd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    kd.n_head_kv = g.n_head_kv;
    kd.head_dim  = g.head_dim;
    m.kv_full    = rad_decl_kv_group(b, nm.f("kv_full"), &kd);
    RadKVGroupDecl kw = kd;
    kw.kind           = RAD_KV_WINDOW;
    kw.window         = m.sliding;
    m.kv_win          = rad_decl_kv_group(b, nm.f("kv_win"), &kw);
    if (!m.kv_full || !m.kv_win) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(kd.dtype);

    /* --- The two rotation bases, as two Geom copies. theta reaches the rope op from here. --- */
    Geom gs = g, gf = g;
    gs.theta = m.theta_sliding;
    gf.theta = m.theta_full;

    const int64_t T = g.max_tok, qd = g.q_dim(), kvd = g.kv_dim();
    m.layers.resize((size_t)g.n_layer);

    m.x       = decl_b(b, nm.f("x"), RAD_BF16, {T, g.n_embd});
    m.q       = decl_b(b, nm.f("attn_q"), RAD_BF16, {T, qd});
    m.k       = decl_b(b, nm.f("attn_k"), RAD_BF16, {T, kvd});
    m.v       = decl_b(b, nm.f("attn_v"), RAD_BF16, {T, kvd});
    /* Per-rank widths, NOT the _all ones: geom_from divides n_ff_all by the world (rad_arch.h)
     * and every block sizes its ops from g.n_ff, so an _all extent here is a shape mismatch that
     * GateQuant reports as a bare RAD_E_INVAL. */
    m.gate_up = decl_b(b, nm.f("ffn_gate_up"), RAD_BF16, {T, 2 * g.n_ff});
    /* The three ActQ rows the blocks read. Each block only ever writes into these. */
    m.h.x      = decl_b(b, nm.f("h"), g.act_dtype, {g.max_tok, g.n_embd});
    m.attn.x   = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, qd});
    m.ffn.x    = decl_b(b, nm.f("ffn"), g.act_dtype, {g.max_tok, g.n_ff});

    m.h_out  = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, g.n_embd});
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    /* Embedding, final norm and head. lm_head is NOT tied (tie_word_embeddings false), so it is
     * its own weight; map_copy_alt still allows a tied checkpoint to convert. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("model.embed_tokens.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.final_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.lm_head = decl_w(b, nm.f("output.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                       RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    m.embed = rw(b, RAD_OP(b, "embed_lookup",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", g.n_embd),
                                      RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                      RAD_INT("vocab_offset", g.vocab_off)),
                           RAD_WEIGHTS(m.token)),
                     {}, {m.x});
    /* Exact, not lossy: each token's embedding comes from one rank, the others add zero. */
    if (g.world > 1) m.embed_ar = decl_all_reduce_exact(b, g, m.x);

    AttnQ::Wire aw{};
    aw.x = m.x; aw.h = m.h; aw.q = m.q; aw.k = m.k; aw.v = m.v; aw.attn = m.attn;
    MlpQ::Wire mw{};
    mw.x = m.x; mw.h = m.h; mw.gate_up = m.gate_up; mw.ffn = m.ffn;

    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.sliding = is_sliding[(size_t)l] != 0;

        const char* pre = nm.ckpt("model.layers.%lld", (long long)l);
        const char* sa  = nm.ckpt("%s.self_attn", pre);
        const char* mlp = nm.ckpt("%s.mlp", pre);

        /* Unfused checkpoint: q, k and v are three tensors, no bias anywhere. AttnQ fuses the
         * three projections into one GEMM at declare time from these three names. */
        AttnQ::Src as{};
        as.norm   = nm.ckpt("%s.input_layernorm.weight", pre);
        as.q      = nm.ckpt("%s.q_proj.weight", sa);
        as.k      = nm.ckpt("%s.k_proj.weight", sa);
        as.v      = nm.ckpt("%s.v_proj.weight", sa);
        as.o      = nm.ckpt("%s.o_proj.weight", sa);
        /* Qwen3-style PER-HEAD norms, head_dim wide. Both or neither. */
        as.q_norm = nm.ckpt("%s.q_norm.weight", sa);
        as.k_norm = nm.ckpt("%s.k_norm.weight", sa);
        /* Current-inclusive window, which is exactly what attn_paged's `window` means, so the
         * checkpoint's 1024 passes verbatim. 0 = full attention. */
        as.window = lay.sliding ? m.sliding : 0;

        const rad_kvgroup grp = lay.sliding ? m.kv_win : m.kv_full;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, grp));

        /* embed_ar stays standalone (step() issues it, as gptoss does): the bf16 plain-norm
         * path (NormQuant::declare, rad_linear.h) rejects a fused collective with no residual
         * to fold, so layer 0 must not absorb it -- on TP2 that is a silent RAD_E_INVAL out of
         * rad_block_attn_q.h. Likewise the fused ar_rmsnorm is only taken when the backend
         * declares it (gptoss's ar_fold_ok). */
        LayerFold f = layer_fold(g, l, g.n_layer, nullptr, 0, false);
        if (g.world == 2 && !rad_op_declared(b, "ar_rmsnorm")) {
            f.mix_ar_in = f.mlp_ar_in = kArNone;
            f.mix_ar_out = f.mlp_ar_out = false;
        }
        /* The per-class Geom carries this layer's rotation base. THIS is the dual-base mechanism. */
        RAD_ARCH_TRY(lay.attn.declare(b, nm, lay.sliding ? gs : gf, (int)l, grp, g.head_dim, aw,
                                      as, f.mix_fold, false, f.mix_ar_in, f.mix_ar_out));

        MlpQ::Src ms{};
        ms.norm = nm.ckpt("%s.post_attention_layernorm.weight", pre);
        ms.gate = nm.ckpt("%s.gate_proj.weight", mlp);
        ms.up   = nm.ckpt("%s.up_proj.weight", mlp);
        ms.down = nm.ckpt("%s.down_proj.weight", mlp);
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, true, f.mlp_add,
                                     f.mlp_ar_in, f.mlp_ar_out));
    }

    /* wadd 0.0: Relic is a plain RMSNorm. A Gemma-style (1+w) would read the same weights and be
     * wrong by the gain's offset. */
    m.final_rms = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(m.final_norm)),
                     {m.x}, {m.h.x});
    m.gather = rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                     {m.h.x}, {m.h_out});
    m.logits_op = rw(b, RAD_OP(b, "logits_gemm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                          RAD_INT("n_vocab", g.n_vocab),
                                          RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(m.lm_head)),
                     {m.h_out}, {m.logits});

    int64_t n_full = 0;
    for (size_t i = 0; i < is_sliding.size(); ++i) n_full += is_sliding[i] ? 0 : 1;
    rad_note(b, "relic: %lld layers (hidden %lld, ff %lld, %lld/%lld heads x %lld), %lld sliding "
                "(window %lld, rope %g) + %lld full (rope %g), %s KV cache, world %d",
             (long long)g.n_layer, (long long)g.n_embd, (long long)g.n_ff_all,
             (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
             (long long)(is_sliding.size() - (size_t)n_full), (long long)m.sliding,
             m.theta_sliding, (long long)n_full, m.theta_full, g.kv_dtype, g.world);
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    RAD_ISSUE(c, m.embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.token),
              brows(m.x, batch->n_tok));
    if (m.embed_ar)
        RAD_ISSUE_N(c, m.embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.x, batch->n_tok), RAD_NONE);

    for (Layer& layer : m.layers) {
        layer.attn.step(c, batch);
        layer.mlp.step(c, batch);
    }

    RAD_ISSUE(c, m.final_rms, brows(m.x, batch->n_tok), RAD_W(m.final_norm),
              brows(m.h.x, batch->n_tok));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out,
                    brows(m.h.x, batch->n_tok), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.h_out, batch->n_out));
        RAD_ISSUE_N(c, m.logits_op, batch->n_out,
                    brows(m.h_out, batch->n_out), RAD_W(m.lm_head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    return RAD_OK;
}

}  // namespace relic_bf16

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(relic_bf16)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(relic_bf16, "relic", "", "0.1.0",
                "Relic-Y2K-20B: Qwen3-family dense, hybrid sliding/full attention with two RoPE "
                "bases (1e4 local / 1e6 global), per-head q/k norms, bf16")
#endif
