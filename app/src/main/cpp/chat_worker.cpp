// Private worker for one GGUF. Each request contains the complete current prompt.
// Responses are length-prefixed UTF-8 pieces terminated by a zero length.
#include "llama.h"
#include "ggml-backend.h"
#include <dlfcn.h>
#include <cstring>
#include <cmath>
#include <ctime>
#include <unistd.h>
#include <sched.h>
#include <arpa/inet.h>
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

static bool read_word(uint32_t &n) {
    if (fread(&n, sizeof n, 1, stdin) != 1) return false;
    n = ntohl(n);
    return true;
}
static FILE *wire;
static bool emit(uint32_t len, const char *bytes = nullptr) {
    uint32_t header = htonl(len);
    return fwrite(&header, sizeof header, 1, wire) == 1 &&
        (!bytes || fwrite(bytes, 1, len, wire) == len) && fflush(wire) == 0;
}
static bool decode(llama_context *ctx, llama_batch_ext *batch, const llama_token *ids, int count, int pos) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        int j = llama_batch_ext_add_token(batch, 0, ids[i]);
        if (j < 0) return false;
        llama_pos p = pos + i;
        llama_batch_ext_set_pos(batch, j, &p);
    }
    llama_batch_ext_set_output_logits(batch, count - 1, true);
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
}
static int offloaded, resident;
static void log_event(ggml_log_level, const char *line, void *) {
    fputs(line, stderr);
    if (auto p = strstr(line, "offloaded ")) sscanf(p, "offloaded %d/", &offloaded);
    char name[40]; float mb;
    if (sscanf(line, "load_tensors: %39s model buffer size = %f MiB", name, &mb) == 2 &&
        (!strcmp(name, "HTP0") || !strcmp(name, "OpenCL"))) resident += int(mb*1024);
}
static int64_t micros() {
    timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return int64_t(t.tv_sec)*1000000 + t.tv_nsec/1000;
}

// Bind CPU inference to the highest-capacity cluster when Android exposes the
// scheduler capacities. This matches the fast cores on big.LITTLE phones and
// is a no-op on devices without that sysfs information.
static void pin_fast_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    long best = -1;
    long capacities[64] = {};
    std::vector<std::pair<long, int>> online;
    for (int cpu = 0; cpu < 64; ++cpu) {
        char path[96];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        long capacity = -1;
        const bool ok = fscanf(f, "%ld", &capacity) == 1;
        fclose(f);
        if (!ok || capacity < 0) continue;
        capacities[cpu] = capacity;
        if (capacity > best) best = capacity;
        online.emplace_back(capacity, cpu);
    }
    if (best >= 0) {
        // Prefer the fast cluster, but keep enough cores on newer Qualcomm
        // Oryon parts. Their scheduler capacity can mark only the prime core
        // at the maximum value; pinning to that one CPU makes token generation
        // collapse to roughly 0.1 token/s.
        const long threshold = best * 3 / 5;
        std::vector<int> selected;
        for (int cpu = 0; cpu < 64; ++cpu) {
            if (capacities[cpu] >= threshold) selected.push_back(cpu);
        }
        if (selected.size() < 4 && online.size() > selected.size()) {
            // Select the four highest-capacity online CPUs instead of trusting
            // a one-core "prime" cluster on an unknown topology.
            std::sort(online.begin(), online.end(), [](auto a, auto b) {
                return a.first > b.first;
            });
            selected.clear();
            const size_t count = std::min<size_t>(4, online.size());
            for (size_t i = 0; i < count; ++i) selected.push_back(online[i].second);
        }
        for (int cpu : selected) CPU_SET(cpu, &set);
        const int count = static_cast<int>(selected.size());
        if (count < 2) return;
        if (sched_setaffinity(0, sizeof(set), &set) == 0) {
            fprintf(stderr, "chat: pinned CPU inference to %d high-capacity cores (%ld)\n", count, best);
        }
        return;
    }
}
static ggml_backend_dev_t device(bool npu) {
    void *lib = dlopen(npu ? "libggml-hexagon.so" : "libggml-opencl.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr,"%s\n",dlerror()); return nullptr; }
    auto reg = reinterpret_cast<ggml_backend_reg_t(*)()>(dlsym(lib,npu ? "ggml_backend_hexagon_reg" : "ggml_backend_opencl_reg"));
    if (!reg) return nullptr;
    auto r = reg(); if (!r) return nullptr;
    ggml_backend_register(r);
    return ggml_backend_dev_by_name(npu ? "HTP0" : "GPUOpenCL");
}
int main(int argc, char **argv) {
    // model, cpu/gpu/npu, context, batch, threads, layers (0=all), KV, FA
    if (argc != 9) return 2;
    wire = fdopen(dup(STDOUT_FILENO), "wb");
    if (!wire || dup2(STDERR_FILENO,STDOUT_FILENO) < 0) return 2;
    llama_log_set(log_event, nullptr);
    llama_backend_init();
    if (!strcmp(argv[2], "CPU")) pin_fast_cpus();
    bool accel = strcmp(argv[2], "CPU") != 0;
    ggml_backend_dev_t devs[] = {accel ? device(!strcmp(argv[2], "NPU")) : nullptr, nullptr};
    if (accel && !devs[0]) return 10;
    auto mp = llama_model_default_params();
    mp.devices = devs;
    mp.n_gpu_layers = accel ? (atoi(argv[6]) == 0 ? 9999 : atoi(argv[6])) : 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    if (accel && (offloaded <= 0 || resident <= 0)) return 11;
    auto vocab = llama_model_get_vocab(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = atoi(argv[3]);
    cp.n_batch = cp.n_ubatch = atoi(argv[4]);
    cp.n_threads_batch = cp.n_threads = atoi(argv[5]);
    cp.flash_attn_type = llama_flash_attn_type(atoi(argv[8]));
    if (!strcmp(argv[7],"Q8")) cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    if (!strcmp(argv[7],"Q4")) cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
    if (cp.n_ctx < 1024 || cp.n_ctx > 65536 || !cp.n_batch || cp.n_batch > 1024) return 2;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    auto batch = llama_batch_ext_init(ctx);
    std::vector<llama_token> ids(cp.n_ctx);
    if (!batch || llama_tokenize(vocab, "Hi", 2, ids.data(), ids.size(), false, false) < 1 ||
        !decode(ctx, batch, ids.data(), 1, 0)) return 4;
    llama_synchronize(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    if (!emit(0x58593138) || !emit(offloaded) || !emit(resident)) return 5;
    uint32_t len, limit, turns;
    while (read_word(len)) {
        if (!len || len > 1048576 || !read_word(limit) || limit < 1 || limit >= cp.n_ctx ||
            !read_word(turns) || turns > 8192) return 6;
        uint32_t params[8];
        for (auto &v : params) if (!read_word(v)) return 6;
        auto f = [&](int i){return int32_t(params[i])/1000.f;};
        std::vector<uint32_t> cuts(turns+1);
        for (auto &cut : cuts) if (!read_word(cut) || cut > len) return 6;
        std::string prompt(len, '\0');
        if (fread(prompt.data(), 1, len, stdin) != len) return 6;
        // Seek the earliest complete exchange that fits, preserving system and user turns.
        auto count = [&](int i) {
            auto text = prompt.substr(0,cuts[0]) + prompt.substr(cuts[i]);
            return llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),true,true);
        };
        auto fits = [&](int n){return n > 0 && n+limit <= cp.n_ctx;};
        int n = count(0);
        if (!fits(n)) {
            int lo = 1, hi = turns;
            while (lo < hi) { int mid=(lo+hi)/2; if (fits(count(mid))) hi=mid; else lo=mid+1; }
            n = count(hi);
            if (!fits(n)) { if (!emit(0xffffffff)) return 5; continue; }
        }
        if (!emit(n)) return 5;
        int64_t begin = micros(), first = 0;
        for (int pos = 0; pos < n; pos += cp.n_batch) {
            if (!decode(ctx, batch, ids.data() + pos, std::min(n-pos, int(cp.n_batch)), pos)) return 8;
        }
        auto sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab),64,f(4),f(5),f(6)));
        if (f(0) <= 0) llama_sampler_chain_add(sampler,llama_sampler_init_greedy());
        else {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(params[1]));
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(f(2), 1));
            llama_sampler_chain_add(sampler, llama_sampler_init_min_p(f(3), 1));
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(f(0)));
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(params[7]));
        }
        uint32_t i=0;
        for (; i < limit; ++i) {
            auto token = llama_sampler_sample(sampler, ctx, -1);
            if (!i) first = micros();
            if (llama_vocab_is_eog(vocab, token)) break;
            char buf[8192];
            int bytes = llama_token_to_piece(vocab, token, buf, sizeof buf, 0, true);
            if (bytes < 0 || (bytes && !emit(bytes, buf))) return 9;
            if (i + 1 < limit && !decode(ctx, batch, &token, 1, n+i)) return 8;
        }
        auto elapsed = micros()-first;
        llama_sampler_free(sampler);
        llama_memory_clear(llama_get_memory(ctx), true);
        if (!emit(0) || !emit(i) || !emit((first-begin)/1000) || !emit(elapsed)) return 5;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
