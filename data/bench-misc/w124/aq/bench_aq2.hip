// bench_aq2.hip (w124 scratch) -- a producer and its consumers: unfused (libr4d's rmsnorm / silu_mul / mul row, then each
// dense op quantising itself) vs fused (exl3i_actq with pre, the dense ops on aq). Usage: bench_aq2 EXL3I.so LIBR4D.so
// [reps]. us = median of reps, the variants round robin (hipEvents).
#include <hip/hip_runtime.h>
#include "exl3i.h"
#include "exl3i_decode.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <vector>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)
static uint64_t RNG = 0x1234567887654321ull;
static uint32_t rnd() { RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (uint32_t)(RNG >> 16); }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static RadTensor tensor(void* d, uint32_t dt, int64_t r0, int64_t r1) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1; t.stride[0] = r1; t.stride[1] = 1; return t;
}
static void* dput(const void* h, size_t n) { void* d; HC(hipMalloc(&d, n)); HC(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); return d; }
static int REPS = 20;
// the variants timed round robin, rep by rep (a clock drift falls on all of them alike); medians
static std::vector<double> tmed(const std::vector<std::function<void()>>& fs) {
    hipEvent_t a, b; HC(hipEventCreate(&a)); HC(hipEventCreate(&b));
    std::vector<std::vector<float>> v(fs.size());
    for (auto& f : fs) f();
    HC(hipDeviceSynchronize());
    for (int r = 0; r < REPS; ++r)
        for (size_t i = 0; i < fs.size(); ++i) {
            HC(hipEventRecord(a, 0)); fs[i](); HC(hipEventRecord(b, 0)); HC(hipEventSynchronize(b));
            float ms; HC(hipEventElapsedTime(&ms, a, b)); v[i].push_back(ms);
        }
    std::vector<double> out;
    for (auto& x : v) { std::sort(x.begin(), x.end()); out.push_back(x[x.size() / 2] * 1000.0); }
    return out;
}

struct W { int N; bool stacked; void *rec, *svh; int Wd; char rate[16]; };

static RadParam f64p(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }

int main(int argc, char** argv) {
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    void* h4 = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!h || !h4) { std::fprintf(stderr, "dlopen %s\n", dlerror()); return 2; }
    if (argc > 3) REPS = std::atoi(argv[3]);
    auto cnt = (int (*)())dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    auto cnt4 = (int (*)())dlsym(h4, "rad_kernel_count");
    auto at4 = (const RadKernelInfo* (*)(int))dlsym(h4, "rad_kernel_at");
    const RadKernelInfo *RA = 0, *RQ = 0, *RN = 0, *RS = 0, *RM = 0;
    for (int i = 0; i < cnt(); ++i) { if (!std::strcmp(at(i)->name, "exl3i_gemm_nt_a8")) RA = at(i); if (!std::strcmp(at(i)->name, "exl3i_actq")) RQ = at(i); }
    for (int i = 0; i < cnt4(); ++i) {
        if (!std::strcmp(at4(i)->name, "rmsnorm_bf16")) RN = at4(i);
        if (!std::strcmp(at4(i)->name, "silu_mul_bf16")) RS = at4(i);
        if (!std::strcmp(at4(i)->name, "mul_bf16")) RM = at4(i);
    }
    struct G { const char* name; const char* pre; int K; bool hout; std::vector<std::pair<int, bool>> ws; };
    const G groups[] = { { "attn norm>qg/k/v", "rmsnorm", 5120, false, { { 12288, false }, { 1024, false }, { 1024, false } } },
                         { "gdn norm>qkv/z+h", "rmsnorm", 5120, true, { { 10240, false }, { 6144, false } } },
                         { "mlp norm>gate_up", "rmsnorm", 5120, false, { { 34816, true } } },
                         { "silu_mul>down", "silu_mul", 17408, false, { { 5120, false } } },
                         { "gate mul>o", "mul", 6144, false, { { 5120, false } } } };
    const int m = 64;   // K4
    std::printf("group               T   unfused: prod + dense = total   fused: actq + dense = total   saved\n");
    for (const G& g : groups)
        for (int T : { 512, 2048, 4096 }) {
            const int K = g.K, xw = !std::strcmp(g.pre, "silu_mul") ? 2 * K : K;
            int np = 0; for (auto& w : g.ws) np += w.second ? 2 : 1;
            std::vector<void*> sv(np);
            for (auto& d : sv) { std::vector<uint16_t> s(K); for (auto& q : s) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f)); d = dput(s.data(), K * 2); }
            std::vector<uint16_t> xh((size_t)T * xw); for (auto& q : xh) q = f2bf(((int)(rnd() & 0xFFFF) - 32768) / 8192.0f);
            void* dx = dput(xh.data(), xh.size() * 2);
            void* dx2 = dput(xh.data(), (size_t)T * K * 2);
            std::vector<float> gain(K, 0.01f); void* dg = dput(gain.data(), K * 4);
            void* dhb; HC(hipMalloc(&dhb, (size_t)T * K * 2));
            const int64_t rb = exl3i_aq_row_bytes(K, np);
            void* daq; HC(hipMalloc(&daq, (size_t)T * rb));
            std::vector<W> ws;
            void* dy; size_t ymax = 0; for (auto& w : g.ws) ymax = std::max(ymax, (size_t)T * w.first * 2); HC(hipMalloc(&dy, ymax));
            void* sc = nullptr; int64_t scmax = 0;
            std::vector<std::vector<RadParam>> P0, P1;
            int plane = 0;
            for (auto& wd : g.ws) {
                W w{}; w.N = wd.first; w.stacked = wd.second; w.Wd = exl3i_row_words(K, m); exl3i_rate_str(m, w.rate);
                RadEncoding e; exl3i_encoding_make(m, EXL3I_CB_MUL1I8, w.stacked, w.N, K, &e);
                std::vector<uint32_t> rec((size_t)(w.N / 16) * w.Wd); for (auto& x : rec) x = rnd() ^ (rnd() << 16);
                std::vector<RadParam> p = { RAD_INT("M", 4096), RAD_INT("N", w.N), RAD_INT("K", K), RAD_STR("rate", w.rate), RAD_STR("codebook", "mul1i8"), RAD_STR("act", "a8g128") };
                RadTensor pl = tensor(rec.data(), RAD_U32, w.N / 16, w.Wd); RadLayout L; int sel = EXL3I_PLANE_RECORD;
                RA->layout(p.data(), 6, EXL3I_OPD_RECORD, &e, &sel, &pl, 1, &L);
                std::vector<char> rl((size_t)L.bytes); RA->relayout(p.data(), 6, EXL3I_OPD_RECORD, &e, &sel, &pl, 1, rl.data(), L.bytes);
                w.rec = dput(rl.data(), rl.size());
                std::vector<uint16_t> svh(w.N); for (auto& q : svh) q = f2h(0.5f + (rnd() & 1023) / 1024.f); w.svh = dput(svh.data(), w.N * 2);
                ws.push_back(w); P0.push_back(p);
                auto p1 = p; p1.push_back(RAD_INT("aq_plane", plane)); p1.push_back(RAD_INT("aq_planes", np)); P1.push_back(p1);
                plane += w.stacked ? 2 : 1;
                RadArgs a{}; a.p = p.data(); a.n_p = 6; scmax = std::max(scmax, RA->scratch(&a));
            }
            HC(hipMalloc(&sc, (size_t)scmax));
            auto dense = [&](int i, bool aq) {
                const W& w = ws[i]; int p0 = 0; for (int j = 0; j < i; ++j) p0 += ws[j].stacked ? 2 : 1;
                RadTensor t[7]{};
                t[0] = tensor(dhb, RAD_BF16, T, K); t[1] = tensor(w.rec, EXL3I_DT_TILES, w.N / 16, w.Wd);
                t[2] = tensor(sv[p0], RAD_F16, 1, K); t[3] = tensor(w.svh, RAD_F16, w.N, 1);
                t[4] = tensor(w.stacked ? sv[p0 + 1] : nullptr, RAD_F16, 1, K); t[5] = tensor(dy, RAD_BF16, T, w.N);
                t[6] = tensor(aq ? daq : nullptr, RAD_U8, T, rb);
                auto& p = aq ? P1[i] : P0[i];
                RadArgs a{}; a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = 7; a.world_size = 1; a.scratch = sc; a.scratch_bytes = scmax;
                if (RA->launch(&a, nullptr) != RAD_OK) { std::fprintf(stderr, "launch failed\n"); std::exit(1); }
            };
            auto prod = [&]() {   // libr4d's row: x -> dhb
                RadArgs a{}; a.world_size = 1; int rc;
                if (!std::strcmp(g.pre, "rmsnorm")) {
                    RadParam p[5] = { RAD_INT("M", T), RAD_INT("n", K), f64p("eps", 1e-6), RAD_STR("dtype", "bf16"), f64p("wadd", 1.0) };
                    RadTensor t[3] = { tensor(dx, RAD_BF16, T, K), tensor(dg, RAD_F32, 1, K), tensor(dhb, RAD_BF16, T, K) };
                    t[1].rank = 1; t[1].shape[0] = K; t[1].stride[0] = 1;
                    a.p = p; a.n_p = 5; a.t = t; a.n_t = 3; rc = RN->launch(&a, nullptr);
                } else if (!std::strcmp(g.pre, "silu_mul")) {
                    RadParam p[3] = { RAD_INT("M", T), RAD_INT("n", K), RAD_STR("dtype", "bf16") };
                    RadTensor t[2] = { tensor(dx, RAD_BF16, T, 2 * K), tensor(dhb, RAD_BF16, T, K) };
                    a.p = p; a.n_p = 3; a.t = t; a.n_t = 2; rc = RS->launch(&a, nullptr);
                } else {
                    RadParam p[3] = { RAD_INT("M", T), RAD_INT("n", K), RAD_STR("dtype", "bf16") };
                    RadTensor t[3] = { tensor(dx, RAD_BF16, T, K), tensor(dx2, RAD_BF16, T, K), tensor(dhb, RAD_BF16, T, K) };
                    a.p = p; a.n_p = 3; a.t = t; a.n_t = 3; rc = RM->launch(&a, nullptr);
                }
                if (rc != RAD_OK) { std::fprintf(stderr, "producer failed %d\n", rc); std::exit(1); }
            };
            auto actq = [&]() {
                RadParam pq[6] = { RAD_INT("M", 4096), RAD_INT("K", K), RAD_INT("planes", np), RAD_STR("pre", g.pre), f64p("eps", 1e-6), f64p("wadd", 1.0) };
                RadTensor t[EXL3I_AQ_N_OPD]{}; t[0] = tensor(dx, RAD_BF16, T, xw);
                for (int i = 0; i < np; ++i) t[1 + i] = tensor(sv[i], RAD_F16, 1, K);
                t[5] = tensor(daq, RAD_U8, T, rb);
                t[6] = tensor(!std::strcmp(g.pre, "mul") ? dx2 : nullptr, RAD_BF16, T, K);
                t[7] = tensor(!std::strcmp(g.pre, "rmsnorm") ? dg : nullptr, RAD_F32, 1, K);
                t[8] = tensor(g.hout ? dhb : nullptr, RAD_BF16, T, K);
                RadArgs a{}; a.p = pq; a.n_p = 6; a.t = t; a.n_t = EXL3I_AQ_N_OPD; a.world_size = 1;
                if (RQ->launch(&a, nullptr) != RAD_OK) { std::fprintf(stderr, "actq failed\n"); std::exit(1); }
            };
            const auto r = tmed({ prod, [&] { for (size_t i = 0; i < ws.size(); ++i) dense((int)i, false); },
                                  [&] { prod(); for (size_t i = 0; i < ws.size(); ++i) dense((int)i, false); },
                                  actq, [&] { for (size_t i = 0; i < ws.size(); ++i) dense((int)i, true); },
                                  [&] { actq(); for (size_t i = 0; i < ws.size(); ++i) dense((int)i, true); } });
            std::printf("%-17s %5d   %6.1f + %7.1f = %7.1f   %6.1f + %7.1f = %7.1f   %6.1f (%.1f%%)\n", g.name, T, r[0], r[1], r[2],
                        r[3], r[4], r[5], r[2] - r[5], 100.0 * (r[2] - r[5]) / r[2]);
            for (auto& w : ws) { HC(hipFree(w.rec)); HC(hipFree(w.svh)); }
            for (void* d : sv) HC(hipFree(d));
            HC(hipFree(dx)); HC(hipFree(dx2)); HC(hipFree(dg)); HC(hipFree(dhb)); HC(hipFree(daq)); HC(hipFree(dy)); HC(hipFree(sc));
        }
    return 0;
}
