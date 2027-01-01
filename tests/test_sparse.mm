#include "../src/metal.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <vector>
using namespace agnes;

namespace {
float bf16(const uint8_t *p, size_t i) {
    uint16_t bits;
    memcpy(&bits, p + 2 * i, 2);
    return std::bit_cast<float>(uint32_t(bits) << 16);
}
void rms_rope(float *v, unsigned dim, const uint8_t *w, unsigned pos) {
    double ss = 0;
    for (unsigned i = 0; i < dim; ++i) ss += double(v[i]) * v[i];
    float inv = float(1.0 / std::sqrt(ss / dim + 1e-6));
    for (unsigned i = 0; i < dim; ++i) v[i] *= inv * (1.f + bf16(w, i));
    for (unsigned j = 0; j < 32; ++j) {
        double ramp = std::clamp((double(j) - 14.0) / 8.0, 0.0, 1.0);
        double phase = double(pos) * std::pow(1e7, -double(j) / 32.0) * (1.0 - 0.75 * ramp);
        double c = std::cos(phase) * (1.0 + 0.1 * std::log(4.0));
        double s = std::sin(phase) * (1.0 + 0.1 * std::log(4.0));
        float a = v[j], b = v[j + 32];
        v[j] = float(c * a - s * b);
        v[j + 32] = float(s * a + c * b);
    }
}
}

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            require(argc == 2, "usage: build/test_sparse WEIGHTS");
            constexpr unsigned N = 2602, NB = N / 4; // 650 complete blocks (> 512, positive threshold) + 2 tail tokens
            Metal gpu;
            Weights w(gpu);
            w.add([NSString stringWithFormat:@"%s/model-00041-of-00139.safetensors", argv[1]]);
            std::string p = "model.language_model.layers.3.self_attn.";
            auto qw = w.get(p + "q_norm.weight", @[@256]);
            auto kw = w.get(p + "k_norm.weight", @[@256]);
            auto iqw = w.get(p + "indexer.q_layernorm.weight", @[@128]);
            auto ikw = w.get(p + "indexer.k_layernorm.weight", @[@128]);
            auto qwRaw = w.view(p + "q_norm.weight", @[@256], @"BF16").ptr;
            auto kwRaw = w.view(p + "k_norm.weight", @[@256], @"BF16").ptr;
            auto iqwRaw = w.view(p + "indexer.q_layernorm.weight", @[@128], @"BF16").ptr;
            auto ikwRaw = w.view(p + "indexer.k_layernorm.weight", @[@128], @"BF16").ptr;

            Buffer qg = gpu.floats(12288), k = gpu.floats(512), v = gpu.floats(512);
            Buffer keys = gpu.floats(N * 512), values = gpu.floats(N * 512);
            Buffer idxQk = gpu.floats(640), idxRaw = gpu.floats(4 * 128);
            Buffer idxBlocks = gpu.floats(NB * 128), idxScores = gpu.floats(NB);
            Buffer idxSel = gpu.floats(512), out = gpu.floats(6144);

            // Deterministic synthetic projections for N=2102 steps, using real Layer 3 norm weights.
            std::mt19937 rng(2026);
            std::normal_distribution<float> dist(0.f, 0.5f);
            std::vector<float> cpuKeys(N * 512), cpuVals(N * 512), cpuRaw(4 * 128), cpuBlocks(NB * 128);
            std::vector<float> lastQg(12288), lastIdxQk(640);

            for (unsigned pos = 0; pos < N; ++pos) {
                auto *qgp = static_cast<float *>(qg.contents);
                auto *kp = static_cast<float *>(k.contents);
                auto *vp = static_cast<float *>(v.contents);
                auto *iqp = static_cast<float *>(idxQk.contents);
                for (unsigned i = 0; i < 512; ++i) { kp[i] = dist(rng); vp[i] = dist(rng); }
                for (unsigned i = 0; i < 640; ++i) iqp[i] = dist(rng);
                if (pos == N - 1) {
                    for (unsigned i = 0; i < 12288; ++i) qgp[i] = dist(rng);
                    memcpy(lastQg.data(), qgp, 12288 * 4);
                    memcpy(lastIdxQk.data(), iqp, 640 * 4);
                } else {
                    memset(qgp, 0, 12288 * 4);
                }
                // CPU reference updates
                for (unsigned h = 0; h < 2; ++h) {
                    memcpy(&cpuKeys[pos * 512 + h * 256], kp + h * 256, 256 * 4);
                    rms_rope(&cpuKeys[pos * 512 + h * 256], 256, kwRaw, pos);
                    memcpy(&cpuVals[pos * 512 + h * 256], vp + h * 256, 256 * 4);
                }
                memcpy(&cpuRaw[(pos & 3) * 128], iqp + 512, 128 * 4);
                if ((pos & 3) == 3) {
                    float *dst = &cpuBlocks[(pos >> 2) * 128];
                    for (unsigned d = 0; d < 128; ++d)
                        dst[d] = 0.25f * (cpuRaw[d] + cpuRaw[128 + d] + cpuRaw[256 + d] + cpuRaw[384 + d]);
                    rms_rope(dst, 128, ikwRaw, pos - 3);
                }
                // GPU step
                @autoreleasepool {
                    auto cb = [gpu.queue commandBuffer];
                    auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    Dispatch d1{"gqk", gpu.pipelines.at("global_qk"), {qg, k, v, qw, kw, keys, values}, {}, 7, 26, 32, {pos, 0}, Param::Fixed, false};
                    Dispatch d2{"iqk", gpu.pipelines.at("indexer_qk"), {idxQk, iqw, ikw, idxRaw, idxBlocks}, {}, 5, 5, 32, {pos, 0}, Param::Fixed, false};
                    d1.encode(e, pos);
                    d2.encode(e, pos);
                    if (pos == N - 1) {
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        Dispatch d3{"isc", gpu.pipelines.at("indexer_score"), {idxQk, idxBlocks, idxScores}, {}, 3, 1, 256, {}, Param::BlockScore, false};
                        d3.encode(e, pos);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        Dispatch d4{"itk", gpu.pipelines.at("indexer_topk"), {idxScores, idxSel}, {}, 2, 1, 256, {}, Param::BlockTopK, false};
                        d4.encode(e, pos);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        Dispatch d5{"ga", gpu.pipelines.at("global_attn"), {qg, keys, values, idxSel, out}, {}, 5, 24, 256, {}, Param::Count, false};
                        d5.encode(e, pos);
                    }
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    require(!cb.error, "GPU error");
                }
            }

            // CPU reference for final step N-1: QSA indexer scores, top-512 blocks, sparse attention.
            for (unsigned h = 0; h < 4; ++h) rms_rope(&lastIdxQk[h * 128], 128, iqwRaw, N - 1);
            std::vector<float> refScores(NB);
            for (unsigned b = 0; b < NB; ++b) {
                double s = 0;
                for (unsigned h = 0; h < 4; ++h) {
                    double d = 0;
                    for (unsigned j = 0; j < 128; ++j) d += double(lastIdxQk[h * 128 + j]) * cpuBlocks[b * 128 + j];
                    if (d > 0) s += d;
                }
                refScores[b] = float(s / std::sqrt(128.0));
            }
            std::vector<unsigned> order(NB);
            std::iota(order.begin(), order.end(), 0u);
            std::partial_sort(order.begin(), order.begin() + 512, order.end(),
                              [&](unsigned a, unsigned b) { return refScores[a] > refScores[b]; });
            auto *gpuSc = static_cast<float *>(idxScores.contents);
            double maxScErr = 0;
            for (unsigned b = 0; b < NB; ++b) maxScErr = std::max(maxScErr, std::abs(double(gpuSc[b]) - refScores[b]));
            auto *gpuSel = static_cast<uint32_t *>(idxSel.contents);
            std::set<unsigned> gpuSet(gpuSel, gpuSel + 512);
            require(gpuSet.size() == 512, "Expected 512 unique selected blocks");
            float thresh = refScores[order[511]];
            for (unsigned b : gpuSet) require(b < NB && refScores[b] >= thresh - 1e-5f, "Selected block below threshold");
            for (unsigned b = 0; b < NB; ++b)
                if (!gpuSet.count(b)) require(refScores[b] <= thresh + 1e-5f, "Missed block above threshold");
            // Use the exact GPU-selected set (identical up to zero-score ties) to verify sparse attention math.
            std::vector<unsigned> attend;
            for (unsigned b : gpuSet) for (unsigned o = 0; o < 4; ++o) attend.push_back(b * 4 + o);
            for (unsigned t = NB * 4; t < N; ++t) attend.push_back(t);
            require(attend.size() == 2050, "Expected 2048 + 2 tail tokens");

            std::vector<float> refOut(6144);
            for (unsigned h = 0; h < 24; ++h) {
                rms_rope(&lastQg[h * 512], 256, qwRaw, N - 1);
                unsigned kv = (h / 12) * 256;
                std::vector<double> sc(attend.size());
                double mx = -1e30;
                for (size_t i = 0; i < attend.size(); ++i) {
                    double d = 0;
                    for (unsigned j = 0; j < 256; ++j) d += double(lastQg[h * 512 + j]) * cpuKeys[attend[i] * 512 + kv + j];
                    sc[i] = d / 16.0;
                    mx = std::max(mx, sc[i]);
                }
                double sum = 0;
                for (double &x : sc) { x = std::exp(x - mx); sum += x; }
                for (unsigned j = 0; j < 256; ++j) {
                    double acc = 0;
                    for (size_t i = 0; i < attend.size(); ++i) acc += (sc[i] / sum) * cpuVals[attend[i] * 512 + kv + j];
                    double gate = 1.0 / (1.0 + std::exp(-double(lastQg[h * 512 + 256 + j])));
                    refOut[h * 256 + j] = float(acc * gate);
                }
            }
            auto *gpuOut = static_cast<float *>(out.contents);
            double diff = 0, norm = 0;
            for (unsigned i = 0; i < 6144; ++i) {
                double e = gpuOut[i] - refOut[i];
                diff += e * e;
                norm += double(refOut[i]) * refOut[i];
            }
            double rel = std::sqrt(diff / norm);
            printf("Sparse QSA Indexer (N=%u, %u->512 blocks + %u tail, thresh=%.6f, maxScoreErr=%.3e): 512/512 valid top-K blocks, attn relL2 = %.3e\n",
                   N, NB, N - NB * 4, thresh, maxScErr, rel);
            require(rel < 1e-5, "Sparse attention output mismatch!");
        } catch (const std::exception &ex) {
            fprintf(stderr, "%s\n", ex.what());
            return 1;
        }
    }
}
