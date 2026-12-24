#include "bevdet.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <thread>
#include <atomic>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
unsigned cfg_post_threads() { return 4; }
void check_finite(const OutputView &values, const std::string &name) {
    const float *p = values.data();
    const size_t n = values.size();
    size_t i = 0;
#if defined(__aarch64__)
    if (p) {
        const uint32x4_t exponent = vdupq_n_u32(0x7f800000U);
        uint32x4_t invalid = vdupq_n_u32(0);
        for (; i + 4 <= n; i += 4) {
            auto bits = vreinterpretq_u32_f32(vld1q_f32(p + i));
            invalid = vorrq_u32(invalid, vceqq_u32(vandq_u32(bits, exponent), exponent));
        }
        if (vmaxvq_u32(invalid))
            throw std::runtime_error("Nonfinite output " + name);
    }
#endif
    for (; i < n; ++i)
        if (!std::isfinite(values[i]))
            throw std::runtime_error("Nonfinite output " + name);
}

void occupancy_argmax_u8(const OutputView &logits, Prediction &pred, int classes) {
    const int nx = pred.nx, ny = pred.ny, nz = pred.nz;
    if (nx <= 0 || ny <= 0 || nz <= 0 || classes <= 0 || classes > 256 || !logits.is_uint8 ||
        !logits.udata)
        throw std::runtime_error("Invalid OCC logits layout");
    const size_t plane = size_t(nx) * ny;
    if (logits.size() != size_t(nz) * classes * plane)
        throw std::runtime_error("Invalid OCC logits size");
    const uint8_t *src = logits.udata;
    pred.occ.resize(size_t(nx) * ny * nz);
    std::vector<uint8_t> labels(plane * nz);  // 临时 [dz][y][x] 布局
    unsigned nthreads = cfg_post_threads();
    if (nthreads > 0 && nthreads > unsigned(nz))
        nthreads = nz;
    // 顺序平面访问：逐 dz 逐 class 流式读取 16KB 平面，max/idx 常驻 cache，
    // 避免按块跨 18 个 16KB 平面随机读导致的 cache miss（板上曾达 ~21ms）。
    auto argmax_range = [&](int dz0, int dz1) {
        std::vector<uint8_t> maxv(plane), idxv(plane);
        for (int dz = dz0; dz < dz1; ++dz) {
            const uint8_t *base = src + size_t(dz) * classes * plane;
            std::memcpy(maxv.data(), base, plane);
            std::memset(idxv.data(), 0, plane);
            for (int c = 1; c < classes; ++c) {
                const uint8_t *p = base + size_t(c) * plane;
                size_t j = 0;
#if defined(__aarch64__)
                const uint8x16_t vc = vdupq_n_u8(uint8_t(c));
                for (; j + 16 <= plane; j += 16) {
                    const uint8x16_t v = vld1q_u8(p + j);
                    const uint8x16_t m = vld1q_u8(maxv.data() + j);
                    const uint8x16_t gt = vcgtq_u8(v, m);
                    const uint8x16_t nm = vbslq_u8(gt, v, m);
                    const uint8x16_t ni = vbslq_u8(gt, vc, vld1q_u8(idxv.data() + j));
                    vst1q_u8(maxv.data() + j, nm);
                    vst1q_u8(idxv.data() + j, ni);
                }
#endif
                for (; j < plane; ++j) {
                    if (p[j] > maxv[j]) {
                        maxv[j] = p[j];
                        idxv[j] = uint8_t(c);
                    }
                }
            }
            std::memcpy(labels.data() + size_t(dz) * plane, idxv.data(), plane);
        }
    };
    if (nthreads <= 1) {
        argmax_range(0, nz);
    } else {
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nthreads; ++t) {
            int d0 = int(nz * t / nthreads), d1 = int(nz * (t + 1) / nthreads);
            th.emplace_back(argmax_range, d0, d1);
        }
        for (auto &x : th)
            x.join();
    }
    // 转置 [dz][y][x] -> [x][y][dz]（按 y 行分线程，避免写冲突）
    auto transpose_range = [&](int y0, int y1) {
        constexpr int B = 16;
        uint8_t block[B][B];
        for (int y = y0; y < y1; ++y) {
            for (int x0 = 0; x0 < nx; x0 += B) {
                const int w = std::min(B, nx - x0);
                for (int dz = 0; dz < nz; ++dz)
                    std::memcpy(block[dz], labels.data() + (size_t(dz) * ny + y) * nx + x0, w);
                for (int j = 0; j < w; ++j) {
                    uint8_t *dst = pred.occ.data() + (size_t(x0 + j) * ny + y) * nz;
                    for (int dz = 0; dz < nz; ++dz)
                        dst[dz] = block[dz][j];
                }
            }
        }
    };
    if (nthreads <= 1) {
        transpose_range(0, ny);
    } else {
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nthreads; ++t) {
            int y0 = int(ny * t / nthreads), y1 = int(ny * (t + 1) / nthreads);
            th.emplace_back(transpose_range, y0, y1);
        }
        for (auto &x : th)
            x.join();
    }
}
} // namespace

Prediction decode(const std::vector<OutputView> &raw, const Json &cfg, Timings *profile) {
    double stage = now_ms();
    std::map<std::string, const OutputView *> values;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (!cfg["outputs"].contains(raw[i].name))
            throw std::runtime_error("Unknown output " + raw[i].name);
        size_t expected = 1;
        for (auto &dimension : cfg["outputs"][raw[i].name])
            expected *= dimension.get<size_t>();
        if (raw[i].size() != expected)
            throw std::runtime_error("Output shape/size mismatch " + raw[i].name);
        if (!values.emplace(raw[i].name, &raw[i]).second)
            throw std::runtime_error("Duplicate output " + raw[i].name);
        if (raw[i].name == "occ_logits") {
            if (!raw[i].is_uint8)
                throw std::runtime_error("occ_logits must be UINT8 quantized output");
        } else {
            if (raw[i].is_uint8)
                throw std::runtime_error("Unexpected UINT8 output: " + raw[i].name);
            check_finite(raw[i], raw[i].name);
        }
    }
    if (profile)
        profile->output_validation = now_ms() - stage;
    stage = now_ms();
    auto get = [&](const std::string &s) -> const OutputView & {
        return *values.at(s);
    };
    const auto &d = cfg["decoder"];
    const int h = cfg["outputs"]["heatmap"][2],
              w = cfg["outputs"]["heatmap"][3];
    const int cells = h * w;
    const auto &heat = get("heatmap");
    const double score_threshold = d["score_threshold"], nms_threshold = d["nms_threshold"];
    const int max_num = d["max_num"].get<int>();
    if (max_num < 0)
        throw std::runtime_error("Negative top-k");
    // 先按阈值过滤候选（sigmoid(x) > thr 等价于 x > logit(thr)），再取 top-k。
    // 大幅减少 nth_element/sort 的元素数（参考实现为全量排序后取前 max_num）。
    const double logit_thr =
        score_threshold > 0 && score_threshold < 1
            ? std::log(score_threshold / (1. - score_threshold))
            : -std::numeric_limits<double>::infinity();
    std::vector<int> order;
    order.reserve(max_num < 1024 ? max_num * 2 : 1024);
    const float thr_f = float(logit_thr);
    for (int i = 0; i < int(heat.size()); ++i)
        if (heat[i] > thr_f)
            order.push_back(i);
    const int top = std::min(max_num, int(order.size()));
    auto cmp = [&](int a, int b) { return heat[a] == heat[b] ? a < b : heat[a] > heat[b]; };
    if (top < int(order.size()))
        std::nth_element(order.begin(), order.begin() + top, order.end(), cmp);
    order.resize(top);
    std::sort(order.begin(), order.end(), cmp);
    const auto &reg = get("reg"), &height = get("height"), &dim = get("dim"), &rot = get("rot"),
               &vel = get("vel");
    const size_t post_max = d["post_max_size"];
    const bool norm_bbox = d["norm_bbox"];
    const auto range = d["post_center_range"].get<std::array<double, 6>>();
    const auto factors = d["nms_rescale_factor"].get<std::vector<double>>();
    Prediction pred;
    std::vector<Box> boxes;
    std::vector<cv::RotatedRect> rects;
    std::vector<cv::Rect2f> bounds;
    boxes.reserve(top);
    rects.reserve(top);
    bounds.reserve(top);
    for (int index : order) {
        const int label = index / cells, p = index % cells;
        const double score = 1. / (1. + std::exp(-double(heat[index])));
        if (score <= score_threshold)
            continue;
        Box b;
        b.label = label;
        b.score = score;
        // Retain the reference expression/FP32 rounding for box coordinates.
        b.v[0] = float((float(p % w) + reg[p]) * d["out_size_factor"].get<int>() *
                           d["voxel_size"][0].get<float>() +
                       d["pc_range"][0].get<float>());
        b.v[1] = float((float(p / w) + reg[cells + p]) * d["out_size_factor"].get<int>() *
                           d["voxel_size"][1].get<float>() +
                       d["pc_range"][1].get<float>());
        b.v[2] = height[p];
        bool valid = true;
        for (int c = 0; c < 3; ++c) {
            b.v[3 + c] = norm_bbox ? std::exp(dim[c * cells + p]) : dim[c * cells + p];
            if (b.v[c] < range[c] || b.v[c] > range[c + 3] || !std::isfinite(b.v[3 + c]) ||
                b.v[3 + c] <= 0)
                valid = false;
        }
        if (!valid)
            continue;
        b.v[6] = std::atan2(rot[p], rot[cells + p]);
        b.v[7] = vel[p];
        b.v[8] = vel[cells + p];
        boxes.push_back(b);
        const double factor = factors.at(label);
        rects.emplace_back(cv::Point2f(b.v[0], b.v[1]),
                           cv::Size2f(b.v[3] * factor, b.v[4] * factor), b.v[6] * 180 / CV_PI);
        bounds.push_back(rects.back().boundingRect2f());
    }
    if (profile)
        profile->detection_decode = now_ms() - stage;
    stage = now_ms();
    std::vector<uint8_t> suppressed(boxes.size());
    std::vector<cv::Point2f> points;
    points.reserve(16);
    for (size_t i = 0; i < boxes.size() && pred.boxes.size() < post_max; ++i) {
        if (suppressed[i])
            continue;
        pred.boxes.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (suppressed[j])
                continue;
            const auto &a = bounds[i], &b = bounds[j];
            const float span = std::max({1.f, rects[i].size.width, rects[i].size.height,
                                         rects[j].size.width, rects[j].size.height});
            const float padding = std::max(1e-3f, span * 1e-4f);
            // Conservative broad phase: retain touching/nearby boxes for the exact
            // same OpenCV intersection and IoU comparison as the reference.
            if (a.x > b.x + b.width + padding || b.x > a.x + a.width + padding ||
                a.y > b.y + b.height + padding || b.y > a.y + a.height + padding)
                continue;
            points.clear();
            cv::rotatedRectangleIntersection(rects[i], rects[j], points);
            const double intersection = points.empty() ? 0 : std::abs(cv::contourArea(points));
            const double total = rects[i].size.area() + rects[j].size.area() - intersection;
            if (total > 0 && intersection / total > nms_threshold)
                suppressed[j] = true;
        }
    }
    if (profile)
        profile->detection_nms = now_ms() - stage;
    stage = now_ms();
    const auto &occ_shape = cfg["outputs"]["occ_logits"];
    pred.nz = occ_shape[1];
    pred.ny = occ_shape[3];
    pred.nx = occ_shape[4];
    occupancy_argmax_u8(*values.at("occ_logits"), pred, cfg["occ"]["classes"].get<int>());
    if (profile)
        profile->occ_decode = now_ms() - stage;
    return pred;
}
