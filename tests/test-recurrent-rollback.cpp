#include "llama-memory-recurrent.h"
#include "llama-model.h"

#include <cstdio>
#include <memory>
#include <vector>

static std::unique_ptr<llama_model> make_qwen4_test_model() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
    model->hparams = {};
    model->hparams.n_layer_all       = 4;
    model->hparams.n_embd            = 64;
    model->hparams.ssm_d_conv        = 4;
    model->hparams.ssm_d_inner       = 64;
    model->hparams.ssm_d_state       = 8;
    model->hparams.ssm_dt_rank       = 8;
    model->hparams.ssm_n_group       = 4;
    model->hparams.dsv4_hc_mult      = 4;
    model->hparams.ple_ngram_size    = 3;
    model->hparams.ple_conv_kernel   = 4;
    model->hparams.ple_n_heads       = 16;
    model->hparams.ple_head_dim      = 128;
    model->hparams.is_ple_impl.reset();
    model->hparams.is_ple_impl.set(2);
    for (uint32_t i = 0; i < 4; ++i) {
        model->hparams.is_recr_impl[i] = (i != 3);
    }
    model->layers.resize(4);
    return model;
}

static llama_ubatch make_ubatch(
        llama_batch_allocr & balloc,
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        std::vector<llama_seq_id> & seq_storage) {
    llama_ubatch ub = balloc.ubatch_reserve(n_tokens, 1);
    seq_storage.assign(1, seq_id);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        ub.pos[i]      = pos_start + (llama_pos) i;
        ub.n_seq_id[i] = 1;
        ub.seq_id[i]   = seq_storage.data();
    }
    return ub;
}

static void test_rs_replay_multi_rollback_parity(const llama_model & model) {
    const uint32_t n_rs_seq = 16;

    // Memory A: progressive multi-step rollback (3 + 2 = 5 tokens trimmed from B=8 verify window)
    llama_memory_recurrent mem_multi(
        model, false, GGML_TYPE_F32, GGML_TYPE_F32, false,
        /*mem_size=*/4, /*n_seq_max=*/4, n_rs_seq, /*rs_replay=*/true,
        [&](int32_t il) { return model.hparams.is_recr(il); });

    // Memory B: single-step rollback (5 tokens trimmed directly) for exact state parity
    llama_memory_recurrent mem_single(
        model, false, GGML_TYPE_F32, GGML_TYPE_F32, false,
        /*mem_size=*/4, /*n_seq_max=*/4, n_rs_seq, /*rs_replay=*/true,
        [&](int32_t il) { return model.hparams.is_recr(il); });

    llama_batch_allocr balloc(1);
    std::vector<llama_seq_id> seq_storage;

    // 1. Prefill 10 tokens (pos 0..9)
    {
        auto ub = make_ubatch(balloc, 0, 0, 10, seq_storage);
        GGML_ASSERT(mem_multi.find_slot(ub));
        GGML_ASSERT(mem_single.find_slot(ub));
        GGML_ASSERT(mem_multi.seq_pos_max(0) == 9);
        GGML_ASSERT(mem_multi.cells[mem_multi.cells[0].tail].rs_pend == 10);
        GGML_ASSERT(mem_multi.cells[mem_multi.cells[0].tail].rs_max == 9);
    }

    // 2. Speculative verify batch B=8 (pos 10..17)
    {
        auto ub = make_ubatch(balloc, 0, 10, 8, seq_storage);
        GGML_ASSERT(mem_multi.find_slot(ub));
        GGML_ASSERT(mem_single.find_slot(ub));

        const auto & c_multi = mem_multi.cells[mem_multi.cells[0].tail];
        GGML_ASSERT(c_multi.pos == 17);
        GGML_ASSERT(c_multi.rs_rep == 10);
        GGML_ASSERT(c_multi.rs_pend == 8);
        GGML_ASSERT(c_multi.rs_max == 8);
    }

    // 3. Multi-call rollback on mem_multi: trim 3 (15..17), then trim 2 (13..14) => pos 12, rs_pend 3
    GGML_ASSERT(mem_multi.seq_rm(0, 15, -1));
    {
        const auto & c = mem_multi.cells[mem_multi.cells[0].tail];
        GGML_ASSERT(c.pos == 14);
        GGML_ASSERT(c.rs_pend == 5);
        GGML_ASSERT(c.rs_max == 5);
    }
    GGML_ASSERT(mem_multi.seq_rm(0, 13, -1));
    {
        const auto & c = mem_multi.cells[mem_multi.cells[0].tail];
        GGML_ASSERT(c.pos == 12);
        GGML_ASSERT(c.rs_pend == 3);
        GGML_ASSERT(c.rs_max == 3);
    }

    // Single-call rollback on mem_single: trim 5 (13..17) directly
    GGML_ASSERT(mem_single.seq_rm(0, 13, -1));
    {
        const auto & cm = mem_multi.cells[mem_multi.cells[0].tail];
        const auto & cs = mem_single.cells[mem_single.cells[0].tail];
        GGML_ASSERT(cm.pos     == cs.pos);
        GGML_ASSERT(cm.rs_pend == cs.rs_pend);
        GGML_ASSERT(cm.rs_max  == cs.rs_max);
    }

    // 4. Next decode (pos 13..16): verify exact rs_rep parity
    {
        auto ub = make_ubatch(balloc, 0, 13, 4, seq_storage);
        GGML_ASSERT(mem_multi.find_slot(ub));
        GGML_ASSERT(mem_single.find_slot(ub));

        const auto & cm = mem_multi.cells[mem_multi.cells[0].tail];
        const auto & cs = mem_single.cells[mem_single.cells[0].tail];
        GGML_ASSERT(cm.rs_rep  == 3 && cs.rs_rep  == 3);
        GGML_ASSERT(cm.rs_pend == 4 && cs.rs_pend == 4);
        GGML_ASSERT(cm.pos     == 16 && cs.pos    == 16);
    }

    // 5. Full ubatch rollback in stages (4 -> 2 -> 0 accepted, back to pos 12) + reject over-rollback
    GGML_ASSERT(mem_multi.seq_rm(0, 15, -1)); // rollback 2 -> pos 14, rs_pend 2, rs_max 2
    GGML_ASSERT(mem_multi.seq_rm(0, 13, -1)); // rollback 2 -> pos 12, rs_pend 0, rs_max 0
    {
        const auto & c = mem_multi.cells[mem_multi.cells[0].tail];
        GGML_ASSERT(c.pos == 12);
        GGML_ASSERT(c.rs_pend == 0);
        GGML_ASSERT(c.rs_max == 0);
    }
    // Over-rollback past committed base state must fail cleanly without mutating pos
    GGML_ASSERT(!mem_multi.seq_rm(0, 12, -1));
    GGML_ASSERT(mem_multi.seq_pos_max(0) == 12);

    // Next 1-token decode after full rollback must replay 0 pending tokens
    {
        auto ub = make_ubatch(balloc, 0, 13, 1, seq_storage);
        GGML_ASSERT(mem_multi.find_slot(ub));
        const auto & c = mem_multi.cells[mem_multi.cells[0].tail];
        GGML_ASSERT(c.pos == 13);
        GGML_ASSERT(c.rs_rep == 0);
        GGML_ASSERT(c.rs_pend == 0);
        GGML_ASSERT(c.rs_max == 0);
    }
}

static void test_snapshot_multi_rollback(const llama_model & model) {
    const uint32_t n_rs_seq = 16;

    llama_memory_recurrent mem(
        model, false, GGML_TYPE_F32, GGML_TYPE_F32, false,
        /*mem_size=*/4, /*n_seq_max=*/4, n_rs_seq, /*rs_replay=*/false,
        [&](int32_t il) { return model.hparams.is_recr(il); });

    llama_batch_allocr balloc(1);
    std::vector<llama_seq_id> seq_storage;

    // Prefill 10 tokens (pos 0..9), then verify 9 tokens (pos 10..18): snapshot rollback budget is 8
    {
        auto ub0 = make_ubatch(balloc, 0, 0, 10, seq_storage);
        GGML_ASSERT(mem.find_slot(ub0));
        auto ub1 = make_ubatch(balloc, 0, 10, 9, seq_storage);
        GGML_ASSERT(mem.find_slot(ub1));
        GGML_ASSERT(mem.cells[mem.cells[0].tail].rs_max == 8);
    }

    // Multi-call rollback: trim 2 (17..18), then trim 3 (14..16) => cumulative rs_idx = 5, pos = 13, rs_max = 3
    GGML_ASSERT(mem.seq_rm(0, 17, -1));
    GGML_ASSERT(mem.rs_idx[0] == 2);
    GGML_ASSERT(mem.seq_pos_max(0) == 16);

    GGML_ASSERT(mem.seq_rm(0, 14, -1));
    GGML_ASSERT(mem.rs_idx[0] == 5);
    GGML_ASSERT(mem.seq_pos_max(0) == 13);
    GGML_ASSERT(mem.cells[mem.cells[0].tail].rs_max == 3);

    // Trimming 4 more (pos 10..13) exceeds remaining budget (3) and must fail without mutating state
    GGML_ASSERT(!mem.seq_rm(0, 10, -1));
    GGML_ASSERT(mem.rs_idx[0] == 5);
    GGML_ASSERT(mem.seq_pos_max(0) == 13);

    // Trimming 3 (pos 11..13) consumes exact remaining budget -> pos 10, rs_idx = 8, rs_max = 0
    GGML_ASSERT(mem.seq_rm(0, 11, -1));
    GGML_ASSERT(mem.rs_idx[0] == 8);
    GGML_ASSERT(mem.seq_pos_max(0) == 10);
    GGML_ASSERT(mem.cells[mem.cells[0].tail].rs_max == 0);

    // Trimming 1 more must fail
    GGML_ASSERT(!mem.seq_rm(0, 10, -1));
    GGML_ASSERT(mem.seq_pos_max(0) == 10);

    // Next ubatch consumes rs_idx via s_copy() and resets rs_idx to 0
    {
        std::vector<llama_ubatch> ubs;
        ubs.push_back(make_ubatch(balloc, 0, 11, 2, seq_storage));
        llama_memory_recurrent_context mctx(&mem, std::move(ubs));
        GGML_ASSERT(mctx.apply());
        const int32_t copied = mctx.s_copy(0);
        GGML_ASSERT(copied == (int32_t) (8 * mem.size + 0));
        GGML_ASSERT(mem.rs_idx[0] == 0);
    }
}

int main() {
    llama_backend_init();
    auto model = make_qwen4_test_model();
    test_rs_replay_multi_rollback_parity(*model);
    test_snapshot_multi_rollback(*model);
    llama_backend_free();
    std::printf("test-recurrent-rollback: ALL PASSED\n");
    return 0;
}
