# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Hugging Face configuration for M2."""

from transformers import PretrainedConfig


class M2Config(PretrainedConfig):
    model_type = "m2"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=160000,
        hidden_size=256,
        intermediate_size=1024,
        moe_intermediate_size=128,
        moe_latent_size=128,
        moe_shared_expert_intermediate_size=256,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        num_local_experts=512,
        num_experts_per_tok=12,
        moe_layer_pattern=None,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        rotary_percent=0.25,
        attention_dropout=0.0,
        reordered_norm=True,
        qk_layernorm=True,
        qk_layernorm_zero_centered_gamma=True,
        qk_layernorm_clip_value=10.0,
        isa=False,
        isa_layer_pattern=None,
        isa_indexcache=0,
        isa_indexcache_mode="reuse",
        isa_indexcache_first_isa_singleton=False,
        isa_indexer_n_heads=None,
        isa_indexer_head_dim=None,
        isa_indexer_rotary_percent=None,
        isa_indexer_rotary_base=None,
        isa_indexer_qk_norm=None,
        isa_indexer_topk=None,
        isa_indexer_block_size=None,
        isa_indexer_block_pool=None,
        isa_indexer_head_aggregation=None,
        isa_indexer_fixed_prefix_blocks=None,
        isa_indexer_fixed_suffix_blocks=None,
        isa_indexer_per_group_topk=None,
        enable_sink_token=True,
        num_sink_tokens=1,
        sink_use_ubiq_kernel=False,
        moe_sink_expert_enable=True,
        moe_sink_expert_share_num=1,
        moe_sink_expert_join_softmax=True,
        moe_sink_expert_gate_value=None,
        moe_router_pre_softmax=False,
        moe_router_score_function="softmax",
        moe_router_dtype=None,
        moe_router_topk_scaling_factor=None,
        moe_use_sonicmoe=False,
        moe_sonicmoe_intermediate_clip_thr=None,
        moe_sonicmoe_intermediate_clip_mode="rms",
        moe_permute_fusion=True,
        first_layer_attn_out_scale=1.0,
        first_layer_ffn_out_scale=1.0,
        attn_out_scale=1.0,
        ffn_out_scale=1.0,
        fp32_residual_connection=True,
        window_size=None,
        window_attention_pattern=None,
        no_rope_pattern=None,
        shortcut_pairs=None,
        shortcut_alpha=0.0,
        oe_enable=False,
        oe_vocab_size=None,
        oe_hash_base=None,
        oe_n_embed_per_ngram=None,
        oe_n_head_per_ngram=None,
        oe_max_ngram_size=None,
        oe_pad_token_id=0,
        mtp_num_layers=0,
        initializer_range=0.02,
        hidden_act="silu",
        use_training_kernels=False,
        rmsnorm_use_ubiq_kernel=False,
        rmsnorm_keep_fp32=False,
        situglu_beta1=4.0,
        situglu_beta2=25.0,
        use_te_activation_func=False,
        logits_soft_clip=None,
        logits_soft_clip_applies_to_loss=True,
        use_ubmoe=False,
        ubmoe_bf16_gemm=None,
        ubmoe_fp8_gemm=None,
        ubmoe_fp8_activation=None,
        use_cache=False,
        tie_word_embeddings=False,
        **kwargs,
    ):
        if isa_indexer_rotary_percent is None:
            isa_indexer_rotary_percent = 0.25
        if isa_indexer_qk_norm is None:
            isa_indexer_qk_norm = False
        if isa_indexer_block_size is None:
            isa_indexer_block_size = 1
        if isa_indexer_block_pool is None:
            isa_indexer_block_pool = "max"
        if isa_indexer_fixed_prefix_blocks is None:
            isa_indexer_fixed_prefix_blocks = 0
        if isa_indexer_fixed_suffix_blocks is None:
            isa_indexer_fixed_suffix_blocks = 0
        if isa_indexer_per_group_topk is None:
            isa_indexer_per_group_topk = False

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_local_experts = num_local_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layer_pattern = moe_layer_pattern or [False] + [True] * (
            num_hidden_layers - 1
        )
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.rotary_percent = rotary_percent
        self.attention_dropout = attention_dropout
        self.reordered_norm = reordered_norm
        self.qk_layernorm = qk_layernorm
        self.qk_layernorm_zero_centered_gamma = qk_layernorm_zero_centered_gamma
        self.qk_layernorm_clip_value = qk_layernorm_clip_value
        self.isa = bool(isa)
        self.isa_layer_pattern = list(
            isa_layer_pattern
            if isa_layer_pattern is not None
            else ([1] * num_hidden_layers if self.isa else [0] * num_hidden_layers)
        )
        self.isa_indexer_n_heads = isa_indexer_n_heads
        self.isa_indexcache = isa_indexcache
        self.isa_indexcache_mode = isa_indexcache_mode
        self.isa_indexcache_first_isa_singleton = isa_indexcache_first_isa_singleton
        if type(isa_indexcache) is not int or isa_indexcache < 0:
            raise ValueError("isa_indexcache must be a nonnegative integer")
        if isa_indexcache:
            if not isa or isa_indexcache != 1 or isa_indexcache_mode != "parallel":
                raise ValueError("Flash IndexCache requires ISA, cache=1 and mode=parallel")
            if isa_indexer_per_group_topk or isa_indexer_block_pool != "mean" or isa_indexer_block_size != 4:
                raise ValueError("Flash IndexCache requires shared mean-block B4 selection")
            first = int(isa_indexcache_first_isa_singleton)
            remaining = sum(self.isa_layer_pattern) - first
            if remaining >= 2 and isa_indexer_n_heads % 2:
                raise ValueError("Parallel IndexCache requires equal head slices per target")
        self.isa_indexer_head_dim = isa_indexer_head_dim
        self.isa_indexer_rotary_percent = isa_indexer_rotary_percent
        self.isa_indexer_rotary_base = (
            rope_theta if isa_indexer_rotary_base is None else isa_indexer_rotary_base
        )
        self.isa_indexer_qk_norm = isa_indexer_qk_norm
        self.isa_indexer_topk = isa_indexer_topk
        self.isa_indexer_block_size = isa_indexer_block_size
        self.isa_indexer_block_pool = isa_indexer_block_pool
        head_aggregation = (
            "weighted_sum" if isa_indexer_head_aggregation is None
            else isa_indexer_head_aggregation
        )
        if head_aggregation not in ("weighted_sum", "sum"):
            raise ValueError("isa_indexer_head_aggregation must be weighted_sum or sum")
        self.isa_indexer_head_aggregation = head_aggregation
        self.isa_indexer_fixed_prefix_blocks = isa_indexer_fixed_prefix_blocks
        self.isa_indexer_fixed_suffix_blocks = isa_indexer_fixed_suffix_blocks
        self.isa_indexer_per_group_topk = isa_indexer_per_group_topk

        if len(self.isa_layer_pattern) != num_hidden_layers:
            raise ValueError(
                "isa_layer_pattern must contain one entry per hidden layer, "
                f"got {len(self.isa_layer_pattern)} for {num_hidden_layers} layers"
            )
        if self.isa:
            if isa_indexer_n_heads is None or isa_indexer_head_dim is None:
                raise ValueError(
                    "ISA requires isa_indexer_n_heads and isa_indexer_head_dim"
                )
            if isa_indexer_topk is None or isa_indexer_topk <= 0:
                raise ValueError("ISA requires a positive isa_indexer_topk")
            if isa_indexer_per_group_topk and isa_indexer_n_heads % num_key_value_heads:
                raise ValueError(
                    "per-group ISA requires isa_indexer_n_heads divisible by "
                    "num_key_value_heads"
                )
            if isa_indexer_block_size < 1 or isa_indexer_topk % isa_indexer_block_size:
                raise ValueError(
                    "isa_indexer_block_size must be positive and divide isa_indexer_topk"
                )
            if isa_indexer_block_pool not in ("max", "mean", "sumexp"):
                raise ValueError("unsupported isa_indexer_block_pool")
            fixed_blocks = (
                isa_indexer_fixed_prefix_blocks + isa_indexer_fixed_suffix_blocks
            )
            if (
                isa_indexer_fixed_prefix_blocks < 0
                or isa_indexer_fixed_suffix_blocks < 0
                or fixed_blocks > isa_indexer_topk // isa_indexer_block_size
            ):
                raise ValueError(
                    "ISA fixed prefix/suffix blocks exceed the top-k budget"
                )
        self.enable_sink_token = enable_sink_token
        self.sink_use_ubiq_kernel = sink_use_ubiq_kernel
        self.num_sink_tokens = num_sink_tokens
        self.moe_sink_expert_enable = moe_sink_expert_enable
        self.moe_sink_expert_share_num = moe_sink_expert_share_num
        self.moe_sink_expert_join_softmax = moe_sink_expert_join_softmax
        self.moe_sink_expert_gate_value = moe_sink_expert_gate_value
        self.moe_router_pre_softmax = moe_router_pre_softmax
        self.moe_router_score_function = moe_router_score_function
        self.moe_router_dtype = moe_router_dtype
        self.moe_router_topk_scaling_factor = moe_router_topk_scaling_factor
        self.moe_use_sonicmoe = moe_use_sonicmoe
        self.moe_sonicmoe_intermediate_clip_thr = moe_sonicmoe_intermediate_clip_thr
        self.moe_sonicmoe_intermediate_clip_mode = moe_sonicmoe_intermediate_clip_mode
        self.moe_permute_fusion = moe_permute_fusion
        self.first_layer_attn_out_scale = first_layer_attn_out_scale
        self.first_layer_ffn_out_scale = first_layer_ffn_out_scale
        self.attn_out_scale = attn_out_scale
        self.ffn_out_scale = ffn_out_scale
        self.fp32_residual_connection = fp32_residual_connection
        self.window_size = window_size
        self.window_attention_pattern = window_attention_pattern
        self.no_rope_pattern = no_rope_pattern
        self.shortcut_pairs = shortcut_pairs
        self.shortcut_alpha = shortcut_alpha
        self.oe_enable = oe_enable
        self.oe_vocab_size = oe_vocab_size
        self.oe_hash_base = vocab_size if oe_hash_base is None else oe_hash_base
        self.oe_n_embed_per_ngram = oe_n_embed_per_ngram
        self.oe_n_head_per_ngram = oe_n_head_per_ngram
        self.oe_max_ngram_size = oe_max_ngram_size
        self.oe_pad_token_id = oe_pad_token_id
        self.mtp_num_layers = mtp_num_layers
        self.initializer_range = initializer_range
        self.hidden_act = hidden_act
        self.use_training_kernels = use_training_kernels
        self.rmsnorm_use_ubiq_kernel = rmsnorm_use_ubiq_kernel
        self.rmsnorm_keep_fp32 = rmsnorm_keep_fp32
        self.situglu_beta1 = situglu_beta1
        self.situglu_beta2 = situglu_beta2
        self.use_te_activation_func = use_te_activation_func
        self.logits_soft_clip_applies_to_loss = logits_soft_clip_applies_to_loss
        self.logits_soft_clip = logits_soft_clip
        self.use_ubmoe = use_ubmoe
        self.ubmoe_bf16_gemm = ubmoe_bf16_gemm
        self.ubmoe_fp8_gemm = ubmoe_fp8_gemm
        self.ubmoe_fp8_activation = ubmoe_fp8_activation
        self.use_cache = use_cache
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
