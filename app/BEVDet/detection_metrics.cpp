#include "detection_metrics.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
static double yaw(const Json &q) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}
static cv::Matx33d rotation(const Json &q) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    return {1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),
            2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)};
}
static double range(const std::string &name) {
    if (name == "pedestrian" || name == "bicycle" || name == "motorcycle")
        return 40;
    if (name == "barrier" || name == "traffic_cone")
        return 30;
    return 50;
}
std::vector<EvalBox> prediction_global(const Frame &frame, const Prediction &pred, const Json &cfg,
                                       int index, bool legacy) {
    std::vector<EvalBox> r;
    if (!frame.meta.contains("cams"))
        return r;
    auto &cam = frame.meta["cams"][cfg["reference_camera"].get<std::string>()];
    auto rot = rotation(cam["ego2global_rotation"]);
    cv::Vec3d trans(cam["ego2global_translation"][0], cam["ego2global_translation"][1],
                    cam["ego2global_translation"][2]);
    auto ego = frame.meta.value("eval_ego_translation", cam["ego2global_translation"]);
    std::map<std::string, std::string> attrs = {{"car", "vehicle.parked"},
                                                {"truck", "vehicle.parked"},
                                                {"trailer", "vehicle.parked"},
                                                {"construction_vehicle", "vehicle.parked"},
                                                {"bus", "vehicle.moving"},
                                                {"bicycle", "cycle.without_rider"},
                                                {"motorcycle", "cycle.without_rider"},
                                                {"pedestrian", "pedestrian.moving"},
                                                {"barrier", ""},
                                                {"traffic_cone", ""}};
    for (auto &b : pred.boxes) {
        EvalBox e;
        e.frame = index;
        e.label = b.label;
        e.score = b.score;
        auto c = rot * cv::Vec3d(b.v[0], b.v[1], b.v[2] - (legacy ? b.v[5] / 2 : 0)) + trans;
        auto v = rot * cv::Vec3d(b.v[7], b.v[8], 0);
        e.center = {c[0], c[1], c[2]};
        e.size = {b.v[4], b.v[3], b.v[5]};
        e.velocity = {v[0], v[1]};
        auto heading = rot * cv::Vec3d(cos(b.v[6]), sin(b.v[6]), 0);
        e.yaw = atan2(heading[1], heading[0]);
        std::string name = cfg["classes"][b.label];
        if (hypot(c[0] - ego[0].get<double>(), c[1] - ego[1].get<double>()) >= range(name))
            continue;
        bool parked = false;
        if ((name == "bicycle" || name == "motorcycle") && frame.meta.contains("bike_racks"))
            for (auto &rack : frame.meta["bike_racks"]) {
                auto R = rotation(rack["rotation"]);
                auto t = rack["translation"];
                auto local = R.t() * (c - cv::Vec3d(t[0], t[1], t[2]));
                auto size = rack["size"];
                if (std::abs(local[0]) <= size[1].get<double>() / 2 &&
                    std::abs(local[1]) <= size[0].get<double>() / 2 &&
                    std::abs(local[2]) <= size[2].get<double>() / 2)
                    parked = true;
            }
        if (parked)
            continue;
        e.attribute = attrs[name];
        if (hypot(v[0], v[1]) > .2) {
            if (name == "bicycle" || name == "motorcycle")
                e.attribute = "cycle.with_rider";
            else if (name == "car" || name == "truck" || name == "trailer" ||
                     name == "construction_vehicle" || name == "bus")
                e.attribute = "vehicle.moving";
        } else if (name == "pedestrian")
            e.attribute = "pedestrian.standing";
        else if (name == "bus")
            e.attribute = "vehicle.stopped";
        r.push_back(e);
    }
    return r;
}
std::vector<EvalBox> ground_truth_detection(const Frame &frame, const Json &cfg, int index) {
    std::vector<EvalBox> r;
    if (!frame.meta.contains("det_gt"))
        return r;
    std::map<std::string, int> labels;
    for (int i = 0; i < int(cfg["classes"].size()); i++)
        labels[cfg["classes"][i]] = i;
    for (auto &g : frame.meta["det_gt"]) {
        EvalBox e;
        e.frame = index;
        e.label = labels.at(g["detection_name"]);
        for (int i = 0; i < 3; i++) {
            e.center[i] = g["translation"][i];
            e.size[i] = g["size"][i];
        }
        for (int i = 0; i < 2; i++)
            e.velocity[i] = g["velocity"][i].is_null() ? NAN : g["velocity"][i].get<double>();
        e.yaw = yaw(g["rotation"]);
        e.attribute = g["attribute_name"];
        r.push_back(e);
    }
    return r;
}
static double interp(double x, const std::vector<double> &xs, const std::vector<double> &ys,
                     double right) {
    if (xs.empty())
        return right;
    if (x < xs.front())
        return ys.front();
    if (x > xs.back())
        return right;
    auto at = std::upper_bound(xs.begin(), xs.end(), x);
    if (at == xs.end())
        return ys.back();
    size_t b = at - xs.begin(), a = b - 1;
    if (xs[b] == xs[a])
        return ys[b];
    return ys[a] + (ys[b] - ys[a]) * (x - xs[a]) / (xs[b] - xs[a]);
}
static std::vector<double> cummean(const std::vector<double> &x) {
    std::vector<double> r;
    double sum = 0, n = 0;
    for (double v : x) {
        if (std::isfinite(v)) {
            sum += v;
            n++;
        }
        r.push_back(n ? sum / n : 0);
    }
    if (!n)
        std::fill(r.begin(), r.end(), 1);
    return r;
}
static double mean(const std::vector<double> &x) {
    double sum = 0, n = 0;
    for (double v : x)
        if (std::isfinite(v)) {
            sum += v;
            n++;
        }
    return n ? sum / n : NAN;
}
Json detection_metrics(const std::vector<EvalBox> &gt, const std::vector<EvalBox> &pred,
                       const Json &cfg) {
    Json out;
    std::vector<double> aps, errors[5];
    const std::string keys[] = {"trans_err", "scale_err", "orient_err", "vel_err", "attr_err"};
    for (int label = 0; label < 10; label++) {
        std::string name = cfg["classes"][label];
        std::map<int, std::vector<const EvalBox *>> byframe;
        size_t positives = 0;
        for (auto &g : gt)
            if (g.label == label) {
                byframe[g.frame].push_back(&g);
                positives++;
            }
        std::vector<int> order;
        for (size_t i = 0; i < pred.size(); i++)
            if (pred[i].label == label)
                order.push_back(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return pred[a].score == pred[b].score ? a > b : pred[a].score > pred[b].score;
        });
        std::vector<double> classaps;
        for (double threshold : {.5, 1., 2., 4.}) {
            std::map<int, std::vector<bool>> taken;
            for (auto &p : byframe)
                taken[p.first].resize(p.second.size());
            std::vector<double> recall, precision, conf, matchedconf, matcherror[5];
            double tp = 0, fp = 0;
            for (int i : order) {
                auto &p = pred[i];
                double distance = INFINITY;
                int match = -1;
                auto &candidates = byframe[p.frame];
                for (size_t j = 0; j < candidates.size(); j++)
                    if (!taken[p.frame][j]) {
                        auto &g = *candidates[j];
                        double d = hypot(g.center[0] - p.center[0], g.center[1] - p.center[1]);
                        if (d < distance) {
                            distance = d;
                            match = j;
                        }
                    }
                if (match >= 0 && distance < threshold) {
                    taken[p.frame][match] = true;
                    tp++;
                    auto &g = *candidates[match];
                    double intersection = 1, ag = 1, ap = 1;
                    for (int d = 0; d < 3; d++) {
                        intersection *= std::min(g.size[d], p.size[d]);
                        ag *= g.size[d];
                        ap *= p.size[d];
                    }
                    double period = name == "barrier" ? CV_PI : 2 * CV_PI,
                           angle = fmod(p.yaw - g.yaw + period / 2, period);
                    if (angle < 0)
                        angle += period;
                    angle = std::abs(angle - period / 2);
                    matcherror[0].push_back(distance);
                    matcherror[1].push_back(1 - intersection / (ag + ap - intersection));
                    matcherror[2].push_back(angle);
                    matcherror[3].push_back(
                        hypot(g.velocity[0] - p.velocity[0], g.velocity[1] - p.velocity[1]));
                    matcherror[4].push_back(
                        g.attribute.empty() ? NAN : (g.attribute == p.attribute ? 0. : 1.));
                    matchedconf.push_back(p.score);
                } else
                    fp++;
                recall.push_back(positives ? tp / positives : 0);
                precision.push_back(tp / (tp + fp));
                conf.push_back(p.score);
            }
            std::vector<double> pr(101), confidence(101);
            if (!matchedconf.empty() && positives)
                for (int r = 0; r <= 100; r++) {
                    pr[r] = interp(r / 100., recall, precision, 0);
                    confidence[r] = interp(r / 100., recall, conf, 0);
                }
            double ap = 0;
            for (int r = 11; r <= 100; r++)
                ap += std::max(0., pr[r] - .1) / .9 / 90;
            classaps.push_back(ap);
            out["label_aps"][name][std::to_string(threshold)] = ap;
            if (threshold == 2) {
                int last = 0;
                for (int r = 0; r <= 100; r++)
                    if (confidence[r] > 0)
                        last = r;
                for (int metric = 0; metric < 5; metric++) {
                    double error = 1;
                    if (last >= 11) {
                        auto cm = cummean(matcherror[metric]);
                        std::reverse(cm.begin(), cm.end());
                        auto mc = matchedconf;
                        std::reverse(mc.begin(), mc.end());
                        std::vector<double> operating;
                        for (int r = 11; r <= last; r++)
                            operating.push_back(interp(confidence[r], mc, cm, cm.back()));
                        error = mean(operating);
                    }
                    if ((name == "traffic_cone" && (metric == 2 || metric == 3 || metric == 4)) ||
                        (name == "barrier" && (metric == 3 || metric == 4)))
                        error = NAN;
                    out["label_tp_errors"][name][keys[metric]] =
                        std::isfinite(error) ? Json(error) : Json(nullptr);
                    errors[metric].push_back(error);
                }
            }
        }
        double ap = mean(classaps);
        out["mean_dist_aps"][name] = ap;
        aps.push_back(ap);
    }
    double map = mean(aps), nds = 5 * map;
    out["mean_ap"] = map;
    for (int k = 0; k < 5; k++) {
        double value = mean(errors[k]);
        out["tp_errors"][keys[k]] = value;
        nds += std::max(0., 1 - value);
    }
    out["nd_score"] = nds / 10;
    return out;
}
