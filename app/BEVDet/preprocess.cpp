#include "bevdet.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <thread>
#include <tuple>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Pillow-compatible bicubic（antialias, 22-bit 系数, uint8 中间结果），输入为
// 1/2 分辨率解码图像 (IMREAD_REDUCED_COLOR_2)。resize 与归一化融合：垂直方向的
// 结果直接经 LUT 写入 NPU 输入缓冲（float32 NCHW 平面布局），不再生成中间
// cropped cv::Mat 或归一化 vector。
namespace {
int g_filter = 0;  // 0=bicubic（Pillow 兼容）, 1=bilinear（support 更小、更快）
double cubic(double x) {
    x = std::abs(x);
    if (g_filter == 1)
        return x < 1 ? 1 - x : 0;
    if (x < 1)
        return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2)
        return ((-.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
}
struct Kernel {
    int start = 0;
    std::vector<int> weights;
};
Kernel kernel(int input, int output, int position) {
    Kernel k;
    if (position < 0 || position >= output)
        return k;
    const double scale = double(input) / output, fs = std::max(1., scale);
    const double support = (g_filter == 1 ? 1. : 2.) * fs, center = (position + .5) * scale;
    k.start = std::max(0, int(center - support + .5));
    const int end = std::min(input, int(center + support + .5));
    std::vector<double> weights;
    double sum = 0;
    for (int i = k.start; i < end; ++i) {
        const double v = cubic((i - center + .5) / fs);
        weights.push_back(v);
        sum += v;
    }
    for (double v : weights) {
        v = v / sum * (1 << 22);
        k.weights.push_back(int(v + (v < 0 ? -.5 : .5)));
    }
    return k;
}
struct ResizePlan {
    std::vector<Kernel> x, y;
    int first_row = 0, row_count = 0;
};
using PlanKey = std::tuple<int, int, int, int, int, int, int, int, int>;
std::shared_ptr<const ResizePlan> resize_plan(int sw, int sh, int rw, int rh, int cx, int cy,
                                              int width, int height) {
    static std::mutex mutex;
    static std::map<PlanKey, std::shared_ptr<const ResizePlan>> cache;
    const PlanKey key(sw, sh, rw, rh, cx, cy, width, height, g_filter);
    std::lock_guard<std::mutex> lock(mutex);
    auto found = cache.find(key);
    if (found != cache.end())
        return found->second;
    auto plan = std::make_shared<ResizePlan>();
    int first = sh, last = 0;
    for (int x = 0; x < width; ++x)
        plan->x.push_back(kernel(sw, rw, cx + x));
    for (int y = 0; y < height; ++y) {
        auto k = kernel(sh, rh, cy + y);
        if (!k.weights.empty()) {
            first = std::min(first, k.start);
            last = std::max(last, k.start + int(k.weights.size()));
        }
        plan->y.push_back(std::move(k));
    }
    plan->first_row = first;
    plan->row_count = std::max(0, last - first);
    if (cache.size() >= 16)
        cache.clear();
    cache.emplace(key, plan);
    return plan;
}
uint8_t clip(int sum) {
    return uint8_t(std::max(0, std::min(255, sum >> 22)));
}
int threads(const Json &cfg) {
    const int n = cfg.value("preprocess_threads", 3);
    if (n < 1 || n > 6)
        throw std::runtime_error("preprocess_threads must be 1..6");
    return n;
}
template <class Function> void cameras(int count, Function fn) {
    if (count == 1) {
        for (int i = 0; i < 6; ++i)
            fn(i);
        return;
    }
    std::atomic<int> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto work = [&]() {
        try {
            for (;;) {
                int i = next.fetch_add(1);
                if (i >= 6)
                    return;
                fn(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error)
                error = std::current_exception();
            next = 6;
        }
    };
    std::vector<std::thread> workers;
    try {
        for (int i = 0; i < count; ++i)
            workers.emplace_back(work);
    } catch (...) {
        next = 6;
        for (auto &worker : workers)
            worker.join();
        throw;
    }
    for (auto &worker : workers)
        worker.join();
    if (error)
        std::rethrow_exception(error);
}

void resize_normalize_into(const cv::Mat &src, int rw, int rh, int cx, int cy, int width,
                           int height, bool reverse, const float lut[3][256],
                           const float mul[3], const float add[3], float *dst_cam) {
    auto plan = resize_plan(src.cols, src.rows, rw, rh, cx, cy, width, height);
    cv::Mat horizontal(plan->row_count, width, CV_8UC3);
    // 水平方向（Pillow 兼容 22-bit 定点，标量；半分辨率后工作量已降为 1/4）
    for (int y = 0; y < plan->row_count; ++y) {
        const uint8_t *source = src.ptr<uint8_t>(plan->first_row + y);
        uint8_t *dest = horizontal.ptr<uint8_t>(y);
        for (int x = 0; x < width; ++x) {
            const auto &k = plan->x[x];
            int s0 = 1 << 21, s1 = 1 << 21, s2 = 1 << 21;
            const uint8_t *pixel = source + k.start * 3;
            for (size_t i = 0; i < k.weights.size(); ++i, pixel += 3) {
                const int weight = k.weights[i];
                s0 += pixel[0] * weight;
                s1 += pixel[1] * weight;
                s2 += pixel[2] * weight;
            }
            dest[x * 3] = clip(s0);
            dest[x * 3 + 1] = clip(s1);
            dest[x * 3 + 2] = clip(s2);
        }
    }
    const size_t plane = size_t(width) * height;
    float *p0 = dst_cam, *p1 = dst_cam + plane, *p2 = dst_cam + 2 * plane;
    std::vector<uint8_t> rowbuf(size_t(width) * 3);
    const int count = width * 3;
    for (int y = 0; y < height; ++y) {
        const auto &k = plan->y[y];
        uint8_t *row = rowbuf.data();
        int offset = 0;
#if defined(__aarch64__)
        for (; offset + 16 <= count; offset += 16) {
            int32x4_t a = vdupq_n_s32(1 << 21), b = a, c = a, d = a;
            for (size_t i = 0; i < k.weights.size(); ++i) {
                const uint8_t *hr = horizontal.ptr<uint8_t>(k.start - plan->first_row + i);
                const uint8x16_t bytes = vld1q_u8(hr + offset);
                const uint16x8_t lo = vmovl_u8(vget_low_u8(bytes)),
                                 hi = vmovl_u8(vget_high_u8(bytes));
                a = vmlaq_n_s32(a, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))),
                                k.weights[i]);
                b = vmlaq_n_s32(b, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo))),
                                k.weights[i]);
                c = vmlaq_n_s32(c, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))),
                                k.weights[i]);
                d = vmlaq_n_s32(d, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi))),
                                k.weights[i]);
            }
            const uint16x8_t lo =
                vcombine_u16(vqmovun_s32(vshrq_n_s32(a, 22)), vqmovun_s32(vshrq_n_s32(b, 22)));
            const uint16x8_t hi =
                vcombine_u16(vqmovun_s32(vshrq_n_s32(c, 22)), vqmovun_s32(vshrq_n_s32(d, 22)));
            vst1q_u8(row + offset, vcombine_u8(vqmovn_u16(lo), vqmovn_u16(hi)));
        }
#endif
        for (; offset < count; ++offset) {
            int sum = 1 << 21;
            for (size_t i = 0; i < k.weights.size(); ++i)
                sum += horizontal.ptr<uint8_t>(k.start - plan->first_row + i)[offset] *
                       k.weights[i];
            row[offset] = clip(sum);
        }
        // 融合归一化：BGR 交错行 -> 3 个 float 平面（NEON，vld3 解交织）
        const size_t rowoff = size_t(y) * width;
        int x = 0;
#if defined(__aarch64__)
        const float32x4_t vadd0 = vdupq_n_f32(add[0]), vadd1 = vdupq_n_f32(add[1]),
                          vadd2 = vdupq_n_f32(add[2]);
        auto store_plane = [&](float *dst, uint8x16_t v, float mulv, float32x4_t addv) {
            const uint16x8_t lo = vmovl_u8(vget_low_u8(v));
            const uint16x8_t hi = vmovl_u8(vget_high_u8(v));
            const float32x4_t m = vdupq_n_f32(mulv);
            float32x4_t f0 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), m), addv);
            float32x4_t f1 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), m), addv);
            float32x4_t f2 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), m), addv);
            float32x4_t f3 = vaddq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), m), addv);
            vst1q_f32(dst, f0);
            vst1q_f32(dst + 4, f1);
            vst1q_f32(dst + 8, f2);
            vst1q_f32(dst + 12, f3);
        };
        for (; x + 16 <= width; x += 16) {
            const uint8x16x3_t px = vld3q_u8(row + x * 3);
            store_plane(p0 + rowoff + x, px.val[0], mul[0], vadd0);
            store_plane(p1 + rowoff + x, px.val[1], mul[1], vadd1);
            store_plane(p2 + rowoff + x, px.val[2], mul[2], vadd2);
        }
#endif
        if (reverse) {
            for (; x < width; ++x) {
                const uint8_t *px = row + x * 3;
                p0[rowoff + x] = lut[0][px[0]];
                p1[rowoff + x] = lut[1][px[1]];
                p2[rowoff + x] = lut[2][px[2]];
            }
        } else {
            for (; x < width; ++x) {
                const uint8_t *px = row + x * 3;
                p0[rowoff + x] = lut[0][px[2]];
                p1[rowoff + x] = lut[1][px[1]];
                p2[rowoff + x] = lut[2][px[0]];
            }
        }
    }
}
} // namespace

void preprocess_into(const std::array<std::vector<uint8_t>, 6> &raw_jpegs, const Json &cfg,
                     std::array<cv::Mat, 6> &originals, float *dst, Timings *profile) {
    g_filter = cfg.value("resize_filter", std::string("bicubic")) == "bilinear" ? 1 : 0;
    const int height = cfg["input_shape"][2], width = cfg["input_shape"][3];
    const int count = threads(cfg);
    const bool reverse = cfg["reverse_pil_rgb"];
    const double extra_scale = cfg["resize_test"], crop_height = cfg["crop_h"];
    const int decode_scale = cfg.value("decode_scale", 2);
    int flags = cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION;
    if (decode_scale == 2)
        flags = cv::IMREAD_REDUCED_COLOR_2 | cv::IMREAD_IGNORE_ORIENTATION;
    else if (decode_scale == 4)
        flags = cv::IMREAD_REDUCED_COLOR_4 | cv::IMREAD_IGNORE_ORIENTATION;
    double begin = now_ms();
    cameras(count, [&](int n) {
        originals[n] = cv::imdecode(raw_jpegs[n], flags);
        if (originals[n].empty())
            throw std::runtime_error("Cannot decode image " + std::to_string(n));
    });
    if (profile)
        profile->image_read_decode = now_ms() - begin;
    float lut[3][256], mul[3], add[3];
    for (int c = 0; c < 3; ++c) {
        const double mean = cfg["mean"][c].get<float>(), stddev = cfg["std"][c].get<float>();
        mul[c] = float(1. / stddev);
        add[c] = float(-mean / stddev);
        for (int value = 0; value < 256; ++value) {
            const float sub = float(double(value) - mean);
            lut[c][value] = float(double(sub) * (1. / stddev));
        }
    }
    begin = now_ms();
    cameras(count, [&](int n) {
        const auto &src = originals[n];
        if (src.empty() || src.type() != CV_8UC3)
            throw std::runtime_error("Expected six CV_8UC3 BGR frames");
        const double scale = double(width) / src.cols + extra_scale;
        const int rw = int(src.cols * scale), rh = int(src.rows * scale);
        if (rw <= 0 || rh <= 0)
            throw std::runtime_error("Invalid resized image dimensions");
        const int cx = std::max(0, rw - width) / 2, cy = int((1 - crop_height) * rh) - height;
        resize_normalize_into(src, rw, rh, cx, cy, width, height, reverse, lut, mul, add,
                              dst + size_t(n) * 3 * height * width);
    });
    if (profile) {
        profile->image_resize = now_ms() - begin;  // resize + normalize 融合
        profile->image_normalize = 0;
    }
}
