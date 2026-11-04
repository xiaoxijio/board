#pragma once
#include "det_occ.h"
struct EvalBox {
    int frame = 0, label = 0;
    double score = 0;
    std::array<double, 3> center{}, size{};
    double yaw = 0;
    std::array<double, 2> velocity{};
    std::string attribute;
};
std::vector<EvalBox> prediction_global(const Frame &, const Prediction &, const Json &, int, bool);
std::vector<EvalBox> ground_truth_detection(const Frame &, const Json &, int);
Json detection_metrics(const std::vector<EvalBox> &, const std::vector<EvalBox> &, const Json &);
