#pragma once
#include "json.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>
using Json = nlohmann::json;
struct Box {
    std::array<double, 9> v{};
    double score = 0;
    int label = 0;
};
struct Prediction {
    std::vector<Box> boxes;
    std::vector<uint8_t> occ;
    int nx = 128, ny = 128, nz = 16;
};
struct Frame {
    std::string token, scene, gt, geometry;
    std::array<std::string, 6> images;
    Json meta;
};
struct Timings {
    std::vector<double> execute;
    double preprocess = 0, geometry_read = 0, postprocess = 0, read_gt = 0, render = 0,
           input_copy = 0, output_copy = 0;
    double image_read_decode = 0, image_resize = 0, image_normalize = 0;
    double output_validation = 0, detection_decode = 0, detection_nms = 0, occ_decode = 0;
};
struct GroundTruth {
    std::vector<uint8_t> labels, mask;
};
// NPU 输出视图：直接指向保持 cache 的 SMR 输出缓冲（execute 后已 flush/invalidate），
// 避免每帧额外 memcpy 大输出（occ_logits 4.7MB）。
struct OutputView {
    std::string name;
    bool is_int32 = false;
    bool is_uint8 = false;
    size_t count = 0;
    const float *fdata = nullptr;
    const int32_t *idata = nullptr;
    const uint8_t *udata = nullptr;
    size_t size() const { return count; }
    const float *data() const { return fdata; }
    float operator[](size_t i) const {
        return is_int32 ? float(idata[i]) : is_uint8 ? float(udata[i]) : fdata[i];
    }
    const int32_t *int_data() const { return idata; }
    const uint8_t *u8_data() const { return udata; }
};
double now_ms();
void save_json(const std::string &, const Json &);
// 六路图像预处理：直接写入 NPU 输入缓冲 dst（float [6,3,256,704] NCHW 平面布局）。
// 解码使用 1/2 分辨率 DCT 缩放（IMREAD_REDUCED_COLOR_2）以加速验证/解码；
// resize + 归一化融合为一遍，originals 保留 800x450 BGR 供可视化使用。
void preprocess_into(const std::array<std::vector<uint8_t>, 6> &raw_jpegs, const Json &,
                     std::array<cv::Mat, 6> &originals, float *dst, Timings * = nullptr);
Prediction decode(const std::vector<OutputView> &, const Json &, Timings * = nullptr);
GroundTruth load_gt(const std::string &, const Json &);
void render(const Frame &, const Prediction &, const GroundTruth *, const std::array<cv::Mat, 6> &,
            const Json &, const std::string &, double, bool);
class NpuRunner {
  public:
    struct Impl;
    std::unique_ptr<Impl> impl;
    NpuRunner(const std::string &, const Json &, unsigned);
    ~NpuRunner();
    // 直接写入指定 slot NPU 输入缓冲的 img 起始地址（float [6,3,256,704] 平面布局）
    float *image_ptr(int slot);
    // geometry: 按 cfg["geometry_inputs"] 顺序的 3 个索引向量
    void prepare_slot(int slot, const std::vector<std::vector<float>> &geometry, Timings &);
    std::vector<OutputView> make_views(int slot, Timings &);
    std::vector<OutputView> execute_sync(int slot, const std::vector<std::vector<float>> &geometry,
                                         unsigned warmup, unsigned repeat, Timings &);
    // 异步双缓冲：trigger(slot) -> CPU 做其他工作 -> wait_slot(slot, execute_wait_ms)
    void trigger(int slot);
    double wait_slot(int slot);
    std::vector<std::string> names() const;
    Json descriptors() const;
    Json input_descriptors() const;
};
