// llref: raw-logit reference runs against the official llama.cpp b13368
// prebuilt libllama (headers from tag b13368, commit 7b923e60a).
// Modes:  score <textfile>   teacher-forced NLL over targets tokens[1..n-1]
//         greedy <n> <prompt> argmax over raw logits, n steps (EOS not stopped)
//         top20 <prompt>      raw first-step logits top-20
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static llama_model * model; static llama_context * ctx; static const llama_vocab * vocab; static int nv;

static std::vector<llama_token> tok(const std::string & s) {
    int n = -llama_tokenize(vocab, s.c_str(), s.size(), nullptr, 0, true, false);
    std::vector<llama_token> t(n);
    if (llama_tokenize(vocab, s.c_str(), s.size(), t.data(), n, true, false) < 0) { fprintf(stderr, "tokenize fail\n"); exit(1); }
    return t;
}
static void run(llama_batch_ext * b, const llama_token * t, int n, int pos0, bool all) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; i++) {
        int idx = llama_batch_ext_add_token(b, 0, t[i]); llama_pos p = pos0 + i;
        llama_batch_ext_set_pos(b, idx, &p);
        if (all || i == n - 1) llama_batch_ext_set_output_logits(b, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) { fprintf(stderr, "decode fail\n"); exit(1); }
}
static void ids(const char * k, const std::vector<llama_token> & v) {
    printf("%s", k); for (size_t i = 0; i < v.size(); i++) printf("%s%d", i ? "," : "", v[i]); printf("\n");
}
static int argmax(const float * l) { return int(std::max_element(l, l + nv) - l); }

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc < 4) { fprintf(stderr, "usage: llref model mode args\n"); return 1; }
    llama_backend_init(); ggml_backend_load_all_from_path(getenv("LLAMA_LIBDIR"));
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    model = llama_model_load_from_file(argv[1], mp); if (!model) return 1;
    vocab = llama_model_get_vocab(model); nv = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = 1; cp.n_threads_batch = 1;
    if (getenv("KVF32")) { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; }
    if (getenv("NOFA")) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    std::string mode = argv[2];
    if (mode == "score") {
        std::ifstream f(argv[3], std::ios::binary); std::stringstream ss; ss << f.rdbuf();
        auto t = tok(ss.str()); int n = t.size();
        printf("tokens=%d\n", n); ids("prompt_ids ", t);
        run(b, t.data(), n, 0, true);
        double nll = 0; int top1 = 0;
        for (int i = 0; i < n - 1; i++) {
            const float * l = llama_get_logits_ith(ctx, i);
            double mx = *std::max_element(l, l + nv), s = 0;
            for (int j = 0; j < nv; j++) s += std::exp(double(l[j]) - mx);
            double lp = double(l[t[i + 1]]) - mx - std::log(s);
            nll -= lp; if (argmax(l) == t[i + 1]) top1++;
            if (i == 0) printf("pos0_target_nll=%.6f\n", -lp);
            if (getenv("PERTOK")) printf("score pos=%d nll=%.6f top1=%d\n", i, -lp, argmax(l));
        }
        printf("ppl tokens_scored=%d mean_nll=%.6f ppl=%.4f top1=%d/%d\n", n - 1, nll / (n - 1), std::exp(nll / (n - 1)), top1, n - 1);
    } else if (mode == "greedy") {
        int N = atoi(argv[3]); std::string p = argv[4];
        auto t = tok(p); printf("PROMPT: %s\n", p.c_str()); ids("prompt_ids ", t);
        run(b, t.data(), t.size(), 0, false);
        std::vector<llama_token> g; int pos = t.size(), eos_at = -1;
        for (int k = 0; k < N; k++) {
            llama_token nx = argmax(llama_get_logits_ith(ctx, -1)); g.push_back(nx);
            if (eos_at < 0 && llama_vocab_is_eog(vocab, nx)) eos_at = k;
            run(b, &nx, 1, pos++, false);
        }
        ids("gen_ids ", g); printf("first_eog_at=%d\n", eos_at);
    } else if (mode == "idstop") {
        std::vector<llama_token> t; std::stringstream ss(argv[3]); std::string x;
        while (std::getline(ss, x, ',')) t.push_back(atoi(x.c_str()));
        run(b, t.data(), t.size(), 0, false);
        const float * l = llama_get_logits_ith(ctx, -1);
        std::vector<int> ix(nv); for (int j = 0; j < nv; j++) ix[j] = j;
        std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](int a, int c) { return l[a] > l[c]; });
        printf("top5"); for (int k = 0; k < 5; k++) printf(" %d:%.6f", ix[k], l[ix[k]]); printf("\n");
    } else if (mode == "top20") {
        std::string p = argv[3]; auto t = tok(p);
        printf("PROMPT: %s\n", p.c_str()); ids("prompt_ids ", t);
        run(b, t.data(), t.size(), 0, false);
        const float * l = llama_get_logits_ith(ctx, -1);
        std::vector<int> ix(nv); for (int j = 0; j < nv; j++) ix[j] = j;
        std::partial_sort(ix.begin(), ix.begin() + 20, ix.end(), [&](int a, int c) { return l[a] > l[c]; });
        printf("top20 pos=%zu", t.size() - 1); for (int k = 0; k < 20; k++) printf(" %d:%.6f", ix[k], l[ix[k]]); printf("\n");
    }
    llama_batch_ext_free(b); llama_free(ctx); llama_model_free(model);
}
