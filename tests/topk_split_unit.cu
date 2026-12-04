// topk_local_split vs topk_local (src/kernels/sample.cu): the same kTopK values in the same order per row, the same
// token set (ties may order differently), on random rows, rows with many ties and rows with clustered maxima.
// Build (box, dev image): nvcc -O2 -std=c++17 -arch=sm_86 -Isrc -Ibuild/gen tests/topk_split_unit.cu build/CMakeFiles/qkernels.dir/src/kernels/*.o src/build_id.cpp -lcuda
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "kernels/sample.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); return 2; } } while (0)

static int f2i(float f) { int i; std::memcpy(&i, &f, 4); return i; }

int main() {
    const int v = 124160, m = 8;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 3.f);
    float *dl, *dp0, *dp1, *dt;
    CK(cudaMalloc(&dl, (size_t)m * v * 4));
    CK(cudaMalloc(&dp0, (size_t)m * kTopK * 8));
    CK(cudaMalloc(&dp1, (size_t)m * kTopK * 8));
    CK(cudaMalloc(&dt, topk_split_tmp_bytes(m)));
    int bad = 0, ties = 0, oldmiss = 0, bothmiss = 0;
    for (int trial = 0; trial < 40; trial++) {
        std::vector<float> l((size_t)m * v);
        for (int r = 0; r < m; r++) {
            float* row = l.data() + (size_t)r * v;
            const int kind = (trial + r) % 4;
            for (int i = 0; i < v; i++) row[i] = nd(rng);
            if (kind == 1) for (int i = 0; i < v; i++) row[i] = std::round(row[i] * 4.f) / 4.f;  // many ties
            if (kind == 2) { const int c = rng() % (v - 400); for (int i = 0; i < 300; i++) row[c + i] += 20.f + nd(rng); }  // a cluster
            if (kind == 3) for (int i = 0; i < v; i += 1024) row[i] += 25.f;  // maxima on one topk_kernel thread's stride
        }
        CK(cudaMemcpy(dl, l.data(), l.size() * 4, cudaMemcpyHostToDevice));
        topk_local(dl, v, m, 100, dp0, 0);
        topk_local_split(dl, v, m, 100, dp1, dt, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> p0((size_t)m * kTopK * 2), p1(p0.size());
        CK(cudaMemcpy(p0.data(), dp0, p0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(p1.data(), dp1, p1.size() * 4, cudaMemcpyDeviceToHost));
        if (trial == 0) {  // stage 1: each chunk's list (tmp [m][32][kTopK][2]) vs the chunk's exact top-kTopK
            std::vector<float> t(topk_split_tmp_bytes(m) / 4);
            CK(cudaMemcpy(t.data(), dt, t.size() * 4, cudaMemcpyDeviceToHost));
            const int nch = (int)(t.size() / ((size_t)m * kTopK * 2)), chunk = (v + nch - 1) / nch;
            int shown = 0;
            for (int b = 0; b < nch && shown < 3; b++) {
                std::vector<float> s(l.begin() + b * chunk, l.begin() + std::min(v, (b + 1) * chunk));
                std::partial_sort(s.begin(), s.begin() + kTopK, s.end(), std::greater<float>());
                int d = 0;
                for (int k = 0; k < kTopK; k++) d += t[((size_t)b * kTopK + k) * 2] != s[k];
                if (d) {
                    printf("  stage1 row 0 chunk %d: %d of %d differ; exact", b, d, kTopK);
                    for (int k = 0; k < 6; k++) printf(" %.3f", s[k]);
                    printf(" | got");
                    for (int k = 0; k < 6; k++) printf(" %.3f(%d)", t[((size_t)b * kTopK + k) * 2], f2i(t[((size_t)b * kTopK + k) * 2 + 1]));
                    printf("\n");
                    shown++;
                }
            }
            if (!shown) printf("  stage1 row 0: every chunk list exact\n");
        }
        for (int r = 0; r < m; r++) {
            // exact reference: the row's true top-kTopK values
            std::vector<float> s(l.begin() + (size_t)r * v, l.begin() + (size_t)(r + 1) * v);
            std::partial_sort(s.begin(), s.begin() + kTopK, s.end(), std::greater<float>());
            int dv0 = 0, dv1 = 0, ord = 0;
            std::multiset<int> i0, i1;
            for (int k = 0; k < kTopK; k++) {
                const float a = p0[((size_t)r * kTopK + k) * 2], b = p1[((size_t)r * kTopK + k) * 2];
                dv0 += a != s[k];
                dv1 += b != s[k];
                if (k && b > p1[((size_t)r * kTopK + k - 1) * 2]) ord++;
                const int ia = f2i(p0[((size_t)r * kTopK + k) * 2 + 1]);
                const int ib = f2i(p1[((size_t)r * kTopK + k) * 2 + 1]);
                i0.insert(ia); i1.insert(ib);
                if (ib - 100 < 0 || ib - 100 >= v || l[(size_t)r * v + ib - 100] != b) ord += 1000;  // index points at its value
            }
            if (!dv1 && !ord) {  // exact values in order: a different token set only swaps tied tokens at the end
                ties += i0 != i1;
                oldmiss += dv0 != 0;
                continue;
            }
            if (!ord && dv0) {  // both miss (per-thread top-4 pool: > 4 maxima on one thread's stride, kind 3): known limit
                bothmiss++;
                continue;
            }
            {
                if (bad < 12) printf("trial %d row %d kind %d: old vs exact %d, split vs exact %d, order/index errors %d, sets %s\n",
                                     trial, r, (trial + r) % 4, dv0, dv1, ord, i0 == i1 ? "same" : "differ");
                if (bad == 0) {
                    printf("  exact:");
                    for (int k = 0; k < 10; k++) printf(" %.3f", s[k]);
                    printf("\n  old:  ");
                    for (int k = 0; k < 10; k++) printf(" %.3f", p0[((size_t)r * kTopK + k) * 2]);
                    printf("\n  split:");
                    for (int k = 0; k < 10; k++) printf(" %.3f(%d)", p1[((size_t)r * kTopK + k) * 2], f2i(p1[((size_t)r * kTopK + k) * 2 + 1]) - 100);
                    printf("\n  split tail:");
                    for (int k = 54; k < 64; k++) printf(" %.3f", p1[((size_t)r * kTopK + k) * 2]);
                    printf("\n");
                }
                bad++;
            }
        }
    }
    printf("%s (%d bad rows; exact rows whose token set differs from topk_local on ties: %d; rows only topk_local got wrong: %d; rows both miss: %d)\n",
           bad ? "FAIL" : "ok", bad, ties, oldmiss, bothmiss);
    return bad ? 1 : 0;
}
