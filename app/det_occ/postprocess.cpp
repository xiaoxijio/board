#include "det_occ.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
void check_finite(const std::vector<float> &values, const std::string &name) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t exponent = vdupq_n_u32(0x7f800000U);
    uint32x4_t invalid = vdupq_n_u32(0);
    for (; i + 4 <= values.size(); i += 4) {
        auto bits = vreinterpretq_u32_f32(vld1q_f32(values.data() + i));
        invalid = vorrq_u32(invalid, vceqq_u32(vandq_u32(bits, exponent), exponent));
    }
    if (vmaxvq_u32(invalid))
        throw std::runtime_error("Nonfinite output " + name);
#endif
    for (; i < values.size(); ++i)
        if (!std::isfinite(values[i]))
            throw std::runtime_error("Nonfinite output " + name);
}

void occupancy(const std::vector<float> &logits, Prediction &pred, int classes) {
    constexpr int block_size = 256;
    alignas(16) float best[block_size];
    alignas(16) uint32_t labels[block_size];
    const int plane = pred.nx * pred.ny;
    if (pred.nx <= 0 || pred.ny <= 0 || pred.nz <= 0 || classes <= 0 || classes > 256 ||
        logits.size() != size_t(plane) * pred.nz * classes)
        throw std::runtime_error("Invalid OCC layout");
    pred.occ.resize(size_t(plane) * pred.nz);
    std::vector<size_t> destination(plane);
    for (int cell = 0; cell < plane; ++cell)
        destination[cell] = size_t(cell % pred.nx * pred.ny + cell / pred.nx) * pred.nz;
#if defined(__aarch64__)
    const uint32x4_t exponent = vdupq_n_u32(0x7f800000U);
    uint32x4_t invalid = vdupq_n_u32(0);
#endif
    for (int z = 0; z < pred.nz; ++z) {
        for (int start = 0; start < plane; start += block_size) {
            const int count = std::min(block_size, plane - start);
            const float *first = logits.data() + size_t(z * classes) * plane + start;
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= count; i += 4) {
                const float32x4_t value = vld1q_f32(first + i);
                vst1q_f32(best + i, value);
                vst1q_u32(labels + i, vdupq_n_u32(0));
                const uint32x4_t bits = vreinterpretq_u32_f32(value);
                invalid = vorrq_u32(invalid, vceqq_u32(vandq_u32(bits, exponent), exponent));
            }
#endif
            for (; i < count; ++i) {
                if (!std::isfinite(first[i]))
                    throw std::runtime_error("Nonfinite output occ_logits");
                best[i] = first[i];
                labels[i] = 0;
            }
            // Process a small spatial tile per class. Reads within each plane are
            // contiguous; best/labels stay in L1. Strict > retains the first class
            // on equal logits, including signed zero, like the original argmax.
            for (int c = 1; c < classes; ++c) {
                const float *source = logits.data() + size_t(z * classes + c) * plane + start;
                i = 0;
#if defined(__aarch64__)
                const uint32x4_t label = vdupq_n_u32(c);
                for (; i + 4 <= count; i += 4) {
                    const float32x4_t value = vld1q_f32(source + i), previous = vld1q_f32(best + i);
                    const uint32x4_t mask = vcgtq_f32(value, previous);
                    vst1q_f32(best + i, vbslq_f32(mask, value, previous));
                    vst1q_u32(labels + i, vbslq_u32(mask, label, vld1q_u32(labels + i)));
                    const uint32x4_t bits = vreinterpretq_u32_f32(value);
                    invalid = vorrq_u32(invalid, vceqq_u32(vandq_u32(bits, exponent), exponent));
                }
#endif
                for (; i < count; ++i) {
                    const float value = source[i];
                    if (!std::isfinite(value))
                        throw std::runtime_error("Nonfinite output occ_logits");
                    if (value > best[i]) {
                        best[i] = value;
                        labels[i] = c;
                    }
                }
            }
            for (i = 0; i < count; ++i)
                pred.occ[destination[start + i] + z] = uint8_t(labels[i]);
        }
    }
#if defined(__aarch64__)
    if (vmaxvq_u32(invalid))
        throw std::runtime_error("Nonfinite output occ_logits");
#endif
}
} // namespace

Prediction decode(const std::vector<std::vector<float>> &raw, const std::vector<std::string> &names,
                  const Json &cfg, Timings *profile) {
    double stage = now_ms();
    std::map<std::string, const std::vector<float> *> values;
    if (raw.size() != names.size())
        throw std::runtime_error("Output names/count mismatch");
    for (size_t i = 0; i < raw.size(); ++i) {
        if (!cfg["outputs"].contains(names[i]))
            throw std::runtime_error("Unknown output " + names[i]);
        size_t expected = 1;
        for (auto &dimension : cfg["outputs"][names[i]])
            expected *= dimension.get<size_t>();
        if (raw[i].size() != expected)
            throw std::runtime_error("Output shape/size mismatch " + names[i]);
        if (!values.emplace(names[i], &raw[i]).second)
            throw std::runtime_error("Duplicate output " + names[i]);
        // OCC finite checks are fused into argmax rather than scanning 18 MiB twice.
        if (names[i] != "occ_logits")
            check_finite(raw[i], names[i]);
    }
    if (profile)
        profile->output_validation = now_ms() - stage;
    stage = now_ms();
    auto get = [&](const std::string &s) -> const std::vector<float> & {
        return *values.at("det_task0_" + s);
    };
    const auto &d = cfg["decoder"];
    const int h = cfg["outputs"]["det_task0_heatmap"][2],
              w = cfg["outputs"]["det_task0_heatmap"][3];
    const int cells = h * w;
    const auto &heat = get("heatmap");
    std::vector<int> order(heat.size());
    std::iota(order.begin(), order.end(), 0);
    const int top = std::min(d["max_num"].get<int>(), int(order.size()));
    if (top < 0)
        throw std::runtime_error("Negative top-k");
    auto cmp = [&](int a, int b) { return heat[a] == heat[b] ? a < b : heat[a] > heat[b]; };
    if (top < int(order.size()))
        std::nth_element(order.begin(), order.begin() + top, order.end(), cmp);
    order.resize(top);
    std::sort(order.begin(), order.end(), cmp);
    const auto &reg = get("reg"), &height = get("height"), &dim = get("dim"), &rot = get("rot"),
               &vel = get("vel");
    const double score_threshold = d["score_threshold"], nms_threshold = d["nms_threshold"];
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
    pred.nx = cfg["outputs"]["occ_logits"][3];
    pred.ny = cfg["outputs"]["occ_logits"][2];
    pred.nz = cfg["occ"]["dz"];
    occupancy(*values.at("occ_logits"), pred, cfg["occ"]["classes"].get<int>());
    if (profile)
        profile->occ_argmax = now_ms() - stage;
    return pred;
}
