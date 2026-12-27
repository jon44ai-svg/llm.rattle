// Greedy reference from llama.cpp (libllama), printing the same lines as
// engine-v17 --debug: "top5 pos=P id:logit x5" for every predicted position,
// then "gen i id". Usage: ref_greedy MODEL IDS(comma) GEN THREADS
// Env: REF_KV_F32=1 f32 KV cache; REF_FLASH=0/1 flash attention off/on.
// Batch-1 prefill of all prompt ids, then one token per decode, like the engine.
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static void top5(const float * lg, int n, int pos) {
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    printf("top5 pos=%d", pos);
    for (int k = 0; k < 5; k++) printf(" %d:%.4f", idx[k], lg[idx[k]]);
    printf("\n");
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s MODEL IDS GEN THREADS\n", argv[0]); return 2; }
    std::vector<llama_token> ids;
    std::stringstream ss(argv[2]);
    for (std::string t; std::getline(ss, t, ',');) ids.push_back(std::atoi(t.c_str()));
    const int gen = std::atoi(argv[3]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = ids.size() + gen + 8;
    cp.n_batch = cp.n_ubatch = std::max<uint32_t>(512, ids.size());
    cp.n_threads = cp.n_threads_batch = std::atoi(argv[4]);
    cp.no_perf = true;
    if (const char * kv = std::getenv("REF_KV_F32"); kv && kv[0] == '1') {  // f32 KV cache, as the engine keeps
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
    }
    if (const char * fa = std::getenv("REF_FLASH"); fa) {
        cp.flash_attn_type = fa[0] == '1' ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (llama_decode(ctx, llama_batch_get_one(ids.data(), ids.size()))) return 1;
    int pos = ids.size() - 1;
    std::vector<llama_token> out;
    for (int i = 0; i < gen; i++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        top5(lg, nv, pos);
        llama_token t = std::max_element(lg, lg + nv) - lg;  // first max = lowest id on ties
        out.push_back(t);
        if (i + 1 == gen) break;
        if (llama_decode(ctx, llama_batch_get_one(&t, 1))) return 1;
        pos++;
    }
    for (size_t i = 0; i < out.size(); i++) printf("gen %zu %d\n", i, out[i]);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
