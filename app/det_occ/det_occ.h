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
    std::string token, scene, gt;
    std::array<std::string, 6> images;
    Json meta;
};
struct Timings {
    std::vector<double> execute;
    double preprocess = 0, postprocess = 0, read_gt = 0, render = 0, input_copy = 0,
           output_copy = 0;
    double image_read_decode = 0, image_resize = 0, image_normalize = 0;
    double output_validation = 0, detection_decode = 0, detection_nms = 0, occ_argmax = 0;
};
struct GroundTruth {
    std::vector<uint8_t> labels, mask;
};
double now_ms();
void save_json(const std::string &, const Json &);
std::vector<float> preprocess(const std::array<std::string, 6> &, const Json &,
                              std::array<cv::Mat, 6> &, Timings * = nullptr);
std::vector<float> preprocess_frames(const std::array<cv::Mat, 6> &, const Json &,
                                     Timings * = nullptr);
Prediction decode(const std::vector<std::vector<float>> &, const std::vector<std::string> &,
                  const Json &, Timings * = nullptr);
GroundTruth load_gt(const std::string &, const Json &);
void render(const Frame &, const Prediction &, const GroundTruth *, const std::array<cv::Mat, 6> &,
            const Json &, const std::string &, double, bool);
class NpuRunner {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    NpuRunner(const std::string &, const Json &, unsigned);
    ~NpuRunner();
    std::vector<std::vector<float>> execute(const std::vector<float> &, unsigned, unsigned,
                                            Timings &);
    std::vector<std::string> names() const;
    Json descriptors() const;
};
