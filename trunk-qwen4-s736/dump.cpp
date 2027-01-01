// s736 diagnostic: per-tensor dump of llama.cpp b13368 qwen4exp decode
// via libllama cb_eval. Usage: dump model.gguf tok tok ...
// One token per batch, f32 KV, no flash-attn, 1 thread.
// Output: "=== pos N token T" then "TENSOR name type ne0,ne1,ne2,ne3 v..."
// for every F32 tensor with <= 16384 elements, then "LOGITS v...".
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool cb(struct ggml_tensor * t, bool ask, void * /*ud*/) {
    if (ask) return true;
    if (t->type != GGML_TYPE_F32) return true;
    const int64_t n = ggml_nelements(t);
    if (n > 16384) return true;
    // only contiguous tensors are dumped raw; mark others
    printf("TENSOR %s ne=%lld,%lld,%lld,%lld contig=%d",
           t->name, (long long)t->ne[0], (long long)t->ne[1],
           (long long)t->ne[2], (long long)t->ne[3],
           ggml_is_contiguous(t) ? 1 : 0);
    if (ggml_is_contiguous(t) && t->data) {
        const float * d = (const float *)t->data;
        for (int64_t i = 0; i < n; i++) printf(" %.9g", d[i]);
    }
    printf("\n");
    fflush(stdout);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: dump model.gguf tok...\n"); return 2; }
    ggml_backend_load_all();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 1; cp.n_ubatch = 1;
    cp.n_threads = 1; cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    for (int i = 2; i < argc; i++) {
        llama_token tok = atoi(argv[i]);
        printf("=== pos %d token %d\n", i - 2, tok); fflush(stdout);
        llama_batch batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed pos %d\n", i - 2); return 1;
        }
        const float * logits = llama_get_logits(ctx);
        const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
        printf("LOGITS");
        for (int j = 0; j < nv; j++) printf(" %.9g", logits[j]);
        printf("\n"); fflush(stdout);
    }
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
