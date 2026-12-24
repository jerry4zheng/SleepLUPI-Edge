// Native ARM64 Android ONNX Runtime C++ benchmark for TinySleepEdgeNet (61.8K)
// and official SomnoNet-Nano (49.2K) post-sleep 8h (960-epoch) & 30s inference.
// Compiles directly with Android NDK clang++ against official onnxruntime-android AAR.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "onnxruntime_cxx_api.h"
#include "nnapi_provider_factory.h"

static double read_vmhwm_mb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0;
            if (std::sscanf(line.c_str(), "VmHWM: %ld kB", &kb) == 1) {
                return static_cast<double>(kb) / 1024.0;
            }
        }
    }
    return -1.0;
}

static std::vector<float> make_det_input(int64_t n_samples) {
    std::vector<float> input_data(static_cast<size_t>(n_samples));
    for (int64_t i = 0; i < n_samples; ++i) {
        double t = static_cast<double>(i) / 128.0;
        input_data[static_cast<size_t>(i)] = static_cast<float>(
            0.7 * std::sin(2.0 * 3.141592653589793 * 1.5 * t) +
            0.3 * std::cos(2.0 * 3.141592653589793 * 10.0 * t)
        );
    }
    return input_data;
}

static void print_stats_json(
    const std::string& label, int64_t n_samples, int threads, int use_nnapi,
    int warmup, int runs, const std::vector<double>& times_ms,
    double out_sum, const std::vector<float>& first5, const std::vector<int64_t>& out_shape
) {
    std::vector<double> sorted = times_ms;
    std::sort(sorted.begin(), sorted.end());
    double mean = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / static_cast<double>(times_ms.size());
    double var = 0.0;
    for (double x : times_ms) var += (x - mean) * (x - mean);
    double sd = (times_ms.size() > 1) ? std::sqrt(var / static_cast<double>(times_ms.size() - 1)) : 0.0;
    double median = (sorted.size() % 2 == 1)
        ? sorted[sorted.size() / 2]
        : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);
    size_t p95_idx = std::min(sorted.size() - 1, static_cast<size_t>(std::ceil(0.95 * sorted.size()) - 1));
    double p95 = sorted[p95_idx];
    double rss_mb = read_vmhwm_mb();

    std::printf(
        "{\"model\":\"%s\",\"n_samples\":%lld,\"threads\":%d,\"nnapi\":%d,\"warmup\":%d,\"runs\":%d,"
        "\"mean_ms\":%.3f,\"median_ms\":%.3f,\"p95_ms\":%.3f,\"min_ms\":%.3f,\"max_ms\":%.3f,\"sd_ms\":%.3f,"
        "\"peak_rss_mb\":%.2f,\"out_sum\":%.6f,\"first5\":[",
        label.c_str(), static_cast<long long>(n_samples), threads, use_nnapi, warmup, runs,
        mean, median, p95, sorted.front(), sorted.back(), sd, rss_mb, out_sum
    );
    for (size_t k = 0; k < first5.size(); ++k) {
        std::printf("%s%.6f", (k ? "," : ""), first5[k]);
    }
    std::printf("],\"out_shape\":[");
    for (size_t k = 0; k < out_shape.size(); ++k) {
        std::printf("%s%lld", (k ? "," : ""), static_cast<long long>(out_shape[k]));
    }
    std::printf("]}\n");
}

int main(int argc, char** argv) {
    if (argc >= 2 && (std::string(argv[1]) == "--chunked-night" || std::string(argv[1]) == "--somnonet-night")) {
        const bool is_generic = (std::string(argv[1]) == "--chunked-night");
        std::string label;
        std::string enc_path;
        std::string dec_path;
        int64_t steps_per_ep = 39;
        int64_t feat_dim = 32;
        int threads = 1;
        int warmup = 2;
        int runs = 10;

        if (is_generic) {
            if (argc < 10) {
                std::fprintf(stderr, "Usage: %s --chunked-night <label> <enc.onnx> <dec.onnx> <steps_per_ep> <feat_dim> <threads> <warmup> <runs>\n", argv[0]);
                return 2;
            }
            label = argv[2];
            enc_path = argv[3];
            dec_path = argv[4];
            steps_per_ep = std::atoll(argv[5]);
            feat_dim = std::atoll(argv[6]);
            threads = std::atoi(argv[7]);
            warmup = std::atoi(argv[8]);
            runs = std::atoi(argv[9]);
        } else {
            if (argc < 7) {
                std::fprintf(stderr, "Usage: %s --somnonet-night <enc.onnx> <dec.onnx> <threads> <warmup> <runs>\n", argv[0]);
                return 2;
            }
            label = "somnonet_nano_night_8h_960ep";
            enc_path = argv[2];
            dec_path = argv[3];
            threads = std::atoi(argv[4]);
            warmup = std::atoi(argv[5]);
            runs = std::atoi(argv[6]);
        }
        try {
            Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "sleep_ort_bench");
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(threads);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            Ort::Session s_enc(env, enc_path.c_str(), opts);
            Ort::Session s_dec(env, dec_path.c_str(), opts);
            Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

            const int64_t chunk_ep = 40;
            const int64_t chunk_samples = chunk_ep * 3840;
            const int64_t n_chunks = 24;
            const int64_t total_ep = n_chunks * chunk_ep;  // 960 epochs = 8 h
            const int64_t n_samples = n_chunks * chunk_samples;  // 960 * 3840 = 8 h @ 128 Hz
            const int64_t chunk_feat_elems = chunk_ep * steps_per_ep * feat_dim;
            std::vector<float> full_input = make_det_input(n_samples);
            std::vector<float> feat_buf(static_cast<size_t>(total_ep * steps_per_ep * feat_dim));
            std::vector<int64_t> chunk_shape = {1, 1, chunk_samples};
            std::vector<int64_t> feat_shape = {1, total_ep * steps_per_ep, feat_dim};
            const char* enc_in[] = {"eeg"};
            const char* enc_out[] = {"feat"};
            const char* dec_in[] = {"feat"};
            const char* dec_out[] = {"logits_30s"};

            auto run_once = [&](double& out_sum, std::vector<float>& first5, std::vector<int64_t>& out_shape, bool record_out) {
                for (int64_t c = 0; c < n_chunks; ++c) {
                    Ort::Value x_c = Ort::Value::CreateTensor<float>(
                        mem_info, full_input.data() + c * chunk_samples, static_cast<size_t>(chunk_samples),
                        chunk_shape.data(), chunk_shape.size()
                    );
                    auto eo = s_enc.Run(Ort::RunOptions{nullptr}, enc_in, &x_c, 1, enc_out, 1);
                    const float* fptr = eo[0].GetTensorData<float>();
                    std::memcpy(feat_buf.data() + c * chunk_feat_elems, fptr, static_cast<size_t>(chunk_feat_elems) * sizeof(float));
                }
                Ort::Value h_t = Ort::Value::CreateTensor<float>(
                    mem_info, feat_buf.data(), feat_buf.size(), feat_shape.data(), feat_shape.size()
                );
                auto outs = s_dec.Run(Ort::RunOptions{nullptr}, dec_in, &h_t, 1, dec_out, 1);
                if (record_out) {
                    auto info = outs[0].GetTensorTypeAndShapeInfo();
                    out_shape = info.GetShape();
                    size_t cnt = info.GetElementCount();
                    const float* ptr = outs[0].GetTensorData<float>();
                    out_sum = 0.0;
                    for (size_t k = 0; k < cnt; ++k) out_sum += static_cast<double>(ptr[k]);
                    first5.clear();
                    for (size_t k = 0; k < std::min<size_t>(5, cnt); ++k) first5.push_back(ptr[k]);
                }
            };

            double out_sum = 0.0;
            std::vector<float> first5;
            std::vector<int64_t> out_shape;
            for (int i = 0; i < warmup; ++i) run_once(out_sum, first5, out_shape, false);

            std::vector<double> times_ms;
            times_ms.reserve(runs);
            for (int i = 0; i < runs; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                run_once(out_sum, first5, out_shape, i == runs - 1);
                auto t1 = std::chrono::steady_clock::now();
                times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            print_stats_json(label, n_samples, threads, 0, warmup, runs, times_ms, out_sum, first5, out_shape);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 1;
        }
    }

    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <model.onnx> <n_samples> <threads> <warmup> <runs> [nnapi=0|1]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const int64_t n_samples = std::atoll(argv[2]);
    const int threads = std::atoi(argv[3]);
    const int warmup = std::atoi(argv[4]);
    const int runs = std::atoi(argv[5]);
    const int use_nnapi = (argc >= 7) ? std::atoi(argv[6]) : 0;

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "sleep_ort_bench");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(threads);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (use_nnapi) {
            uint32_t nnapi_flags = 0;
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(opts, nnapi_flags));
        }

        Ort::Session session(env, model_path.c_str(), opts);
        Ort::AllocatorWithDefaultOptions alloc;
        auto in_name_ptr = session.GetInputNameAllocated(0, alloc);
        const char* input_names[] = {in_name_ptr.get()};

        const size_t n_outputs = session.GetOutputCount();
        std::vector<Ort::AllocatedStringPtr> out_ptrs;
        std::vector<const char*> output_names;
        for (size_t i = 0; i < n_outputs; ++i) {
            out_ptrs.push_back(session.GetOutputNameAllocated(i, alloc));
            output_names.push_back(out_ptrs.back().get());
        }

        std::vector<float> input_data = make_det_input(n_samples);
        std::vector<int64_t> input_shape = {1, 1, n_samples};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_data.data(), input_data.size(), input_shape.data(), input_shape.size()
        );

        for (int i = 0; i < warmup; ++i) {
            auto outs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names.data(), n_outputs);
            (void)outs;
        }

        std::vector<double> times_ms;
        times_ms.reserve(runs);
        double out0_sum = 0.0;
        std::vector<float> first5;
        std::vector<int64_t> out_last_shape;

        for (int i = 0; i < runs; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            auto outs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names.data(), n_outputs);
            auto t1 = std::chrono::steady_clock::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            if (i == runs - 1) {
                auto& o = outs.back();
                auto info = o.GetTensorTypeAndShapeInfo();
                out_last_shape = info.GetShape();
                size_t cnt = info.GetElementCount();
                const float* ptr = o.GetTensorData<float>();
                out0_sum = 0.0;
                for (size_t k = 0; k < cnt; ++k) out0_sum += static_cast<double>(ptr[k]);
                first5.clear();
                for (size_t k = 0; k < std::min<size_t>(5, cnt); ++k) first5.push_back(ptr[k]);
            }
        }
        print_stats_json(model_path, n_samples, threads, use_nnapi, warmup, runs, times_ms, out0_sum, first5, out_last_shape);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
