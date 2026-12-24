#include "bevdet.h"
#include <algorithm>
#include <cmath>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
static const cv::Vec3b palette[] = {{0, 0, 0},     {144, 128, 112}, {60, 20, 220},  {80, 127, 255},
                                    {0, 158, 255}, {70, 150, 233},  {99, 61, 255},  {230, 0, 0},
                                    {79, 79, 47},  {0, 140, 255},   {71, 99, 255},  {191, 207, 0},
                                    {75, 0, 175},  {75, 0, 75},     {60, 180, 112}, {135, 184, 222},
                                    {0, 175, 0},   {251, 249, 248}};
static void text(cv::Mat &m, const std::string &s, cv::Point p, double scale = .6,
                 cv::Scalar color = {235, 235, 235}) {
    cv::putText(m, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}
static cv::Scalar color(int c) {
    auto v = palette[c];
    return {double(v[0]), double(v[1]), double(v[2])};
}
static std::array<cv::Vec3d, 8> corners(const Box &b) {
    std::array<cv::Vec3d, 8> r;
    int xyz[8][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0},
                     {1, 0, 0}, {1, 0, 1}, {1, 1, 1}, {1, 1, 0}};
    double c = cos(b.v[6]), s = sin(b.v[6]);
    for (int i = 0; i < 8; i++) {
        double x = (xyz[i][0] - .5) * b.v[3], y = (xyz[i][1] - .5) * b.v[4];
        r[i] = {b.v[0] + c * x - s * y, b.v[1] + s * x + c * y, b.v[2] + (xyz[i][2] - .5) * b.v[5]};
    }
    return r;
}
static cv::Matx44d pose(const Json &r, const Json &t) {
    double w = r[0], x = r[1], y = r[2], z = r[3], n = sqrt(w * w + x * x + y * y + z * z);
    w /= n;
    x /= n;
    y /= n;
    z /= n;
    return {1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            t[0].get<double>(),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            t[1].get<double>(),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
            t[2].get<double>(),
            0,
            0,
            0,
            1};
}
static cv::Mat occ_panel(const std::string &title, const std::vector<uint8_t> &labels,
                         const std::vector<uint8_t> *mask, const Json &cfg, bool view3d) {
    cv::Mat panel(640, 640, CV_8UC3, cv::Scalar(248, 249, 251));
    cv::rectangle(panel, {0, 0, 640, 42}, {40, 31, 24}, -1);
    text(panel, title, {16, 28});
    if (labels.empty())
        return panel;
    int side = cfg["occ"]["crop"][1].get<int>() - cfg["occ"]["crop"][0].get<int>(),
        nz = cfg["occ"]["dz"];
    auto valid = [&](int x, int y, int z) {
        if (x < 0 || x >= side || y < 0 || y >= side || z < 0 || z >= nz)
            return false;
        size_t i = (x * side + y) * nz + z;
        return (!mask || (*mask)[i]) && labels[i] > 0 && labels[i] < 17;
    };
    if (!view3d) {
        cv::Mat map(side, side, CV_8UC3, cv::Scalar(245, 245, 245));
        for (int x = 0; x < side; x++)
            for (int y = 0; y < side; y++)
                for (int z = nz - 1; z >= 0; z--) {
                    size_t i = (x * side + y) * nz + z;
                    if ((!mask || (*mask)[i]) && labels[i] < 17) {
                        map.at<cv::Vec3b>(side - 1 - x, side - 1 - y) = palette[labels[i]];
                        break;
                    }
                }
        cv::Mat scaled;
        cv::resize(map, scaled, {544, 544}, 0, 0, cv::INTER_NEAREST);
        scaled.copyTo(panel(cv::Rect(48, 64, 544, 544)));
        return panel;
    }
    struct Face {
        std::array<cv::Point, 4> points;
        cv::Scalar color;
        double depth;
    };
    std::vector<Face> faces;
    double bound = cfg["occ"]["bound"], voxel = cfg["occ"]["voxel_size"],
           zmin = cfg["occ"]["z_min"], az = 225. * CV_PI / 180, el = 27. * CV_PI / 180;
    cv::Vec3d right(-sin(az), cos(az), 0), up(-cos(az) * sin(el), -sin(az) * sin(el), cos(el)),
        camera(cos(az) * cos(el), sin(az) * cos(el), sin(el));
    double lo0 = 1e9, hi0 = -1e9, lo1 = 1e9, hi1 = -1e9;
    for (int x : {-1, 1})
        for (int y : {-1, 1})
            for (double z : {zmin, zmin + nz * voxel}) {
                cv::Vec3d p(x * bound, y * bound, z);
                lo0 = std::min(lo0, p.dot(right));
                hi0 = std::max(hi0, p.dot(right));
                lo1 = std::min(lo1, -p.dot(up));
                hi1 = std::max(hi1, -p.dot(up));
            }
    double scale = std::min(592 / (hi0 - lo0), 514 / (hi1 - lo1)),
           ox = (640 - scale * (hi0 - lo0)) / 2, oy = 66 + (514 - scale * (hi1 - lo1)) / 2;
    const int offsets[3][4][3] = {{{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}},
                                  {{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}},
                                  {{0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
    double shades[] = {.76, .88, 1};
    for (int x = 0; x < side; x++)
        for (int y = 0; y < side; y++)
            for (int z = 0; z < nz; z++)
                if (valid(x, y, z))
                    for (int face = 0; face < 3; face++) {
                        if (valid(x - (face == 0), y - (face == 1), z + (face == 2)))
                            continue;
                        Face f;
                        f.depth = 0;
                        f.color = color(labels[(x * side + y) * nz + z]) * shades[face];
                        for (int k = 0; k < 4; k++) {
                            auto &o = offsets[face][k];
                            cv::Vec3d p(-bound + (x + o[0]) * voxel, -bound + (y + o[1]) * voxel,
                                        zmin + (z + o[2]) * voxel);
                            f.points[k] = {int(lround((p.dot(right) - lo0) * scale + ox)),
                                           int(lround((-p.dot(up) - lo1) * scale + oy))};
                            f.depth += p.dot(camera) / 4;
                        }
                        faces.push_back(f);
                    }
    std::stable_sort(faces.begin(), faces.end(),
                     [](const Face &a, const Face &b) { return a.depth < b.depth; });
    for (auto &f : faces)
        cv::fillConvexPoly(panel, f.points.data(), 4, f.color, cv::LINE_AA);
    text(panel, "OCC: +/-" + std::to_string(bound) + " m", {20, 626}, .45, {80, 80, 80});
    return panel;
}
void render(const Frame &frame, const Prediction &pred, const GroundTruth *gt,
            const std::array<cv::Mat, 6> &images, const Json &cfg, const std::string &path,
            double threshold, bool view3d) {
    cv::Mat canvas(1480, 1920, CV_8UC3, cv::Scalar(248, 249, 251));
    cv::rectangle(canvas, {0, 0, 1920, 60}, {40, 31, 24}, -1);
    text(canvas, "LQ560 / BEVDet r1 + FlashOCC", {20, 27}, .8);
    text(canvas, frame.scene + " / " + frame.token, {20, 50}, .45);
    std::vector<Box> boxes;
    for (auto &b : pred.boxes)
        if (b.score >= threshold)
            boxes.push_back(b);
    int display[] = {0, 1, 2, 3, 4, 5};
    const int edges[][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                            {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    for (int slot = 0; slot < 6; slot++) {
        int i = display[slot];
        auto image = images[i].clone();
        std::string name = cfg["cameras"][i];
        if (frame.meta.contains("cams")) {
            auto &cam = frame.meta["cams"][name];
            auto &key = frame.meta["cams"][cfg["reference_camera"].get<std::string>()];
            auto global = pose(key["ego2global_rotation"], key["ego2global_translation"]);
            auto sensor = pose(cam["ego2global_rotation"], cam["ego2global_translation"]) *
                          pose(cam["sensor2ego_rotation"], cam["sensor2ego_translation"]);
            auto matrix = sensor.inv() * global;
            cv::Matx33d intrinsic;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    intrinsic(r, c) = cam["cam_intrinsic"][r][c];
            // 解码图像可能是 1/2 分辨率（800x450），按实际图像尺寸缩放内参
            const double sx = image.cols / cam.value("w", 1600.0);
            const double sy = image.rows / cam.value("h", 900.0);
            intrinsic(0, 0) *= sx;
            intrinsic(0, 1) *= sx;
            intrinsic(0, 2) *= sx;
            intrinsic(1, 1) *= sy;
            intrinsic(1, 2) *= sy;
            for (auto &b : boxes) {
                auto xyz = corners(b);
                int oc = 0;
                auto classes = cfg["classes"];
                std::string label = classes[b.label];
                const std::vector<std::string> occ = {
                    "others",     "barrier",    "bicycle",
                    "bus",        "car",        "construction_vehicle",
                    "motorcycle", "pedestrian", "traffic_cone",
                    "trailer",    "truck"};
                auto found = std::find(occ.begin(), occ.end(), label);
                if (found != occ.end())
                    oc = found - occ.begin();
                for (auto &e : edges) {
                    cv::Vec3d endpoints[2];
                    for (int k = 0; k < 2; k++) {
                        auto p = xyz[e[k]];
                        auto q = matrix * cv::Vec4d(p[0], p[1], p[2], 1);
                        endpoints[k] = {q[0], q[1], q[2]};
                    }
                    auto &a = endpoints[0];
                    auto &v = endpoints[1];
                    if (a[2] < .5 && v[2] < .5)
                        continue;
                    if (a[2] < .5)
                        a += (v - a) * ((.5 - a[2]) / (v[2] - a[2]));
                    if (v[2] < .5)
                        v += (a - v) * ((.5 - v[2]) / (a[2] - v[2]));
                    auto u = intrinsic * a, uv = intrinsic * v;
                    cv::Point p1(int(std::max(-1e5, std::min(1e5, u[0] / u[2]))),
                                 int(std::max(-1e5, std::min(1e5, u[1] / u[2])))),
                        p2(int(std::max(-1e5, std::min(1e5, uv[0] / uv[2]))),
                           int(std::max(-1e5, std::min(1e5, uv[1] / uv[2]))));
                    if (cv::clipLine(image.size(), p1, p2))
                        cv::line(image, p1, p2, color(oc), 3, cv::LINE_AA);
                }
            }
        }
        cv::Mat scaled;
        cv::resize(image, scaled, {628, 348});
        text(scaled, name, {12, 25}, .6, {255, 255, 255});
        scaled.copyTo(canvas(cv::Rect(slot % 3 * 640 + 6, 60 + slot / 3 * 360 + 6, 628, 348)));
    }
    cv::Mat bev(640, 640, CV_8UC3, cv::Scalar(250, 250, 250));
    cv::rectangle(bev, {0, 0, 640, 42}, {40, 31, 24}, -1);
    text(bev, "DETECTION / BEV", {16, 28});
    // BEV 检测范围 ±51.2m（0.8m/格）：640x640 面板采用 5.9 px/m，±51.2m 均可见
    auto project = [](cv::Vec3d p) {
        return cv::Point(int(lround(320 - p[1] * 5.9)), int(lround(336 - p[0] * 5.9)));
    };
    for (int m = 10; m <= 50; m += 10) {
        cv::circle(bev, {320, 336}, int(m * 5.9), {170, 170, 170}, 1, cv::LINE_AA);
        text(bev, std::to_string(m) + "m", {324, 336 - int(m * 5.9)}, .4, {80, 80, 80});
    }
    cv::rectangle(bev, {320 - int(51.2 * 5.9), 336 - int(51.2 * 5.9),
                        int(102.4 * 5.9), int(102.4 * 5.9)}, {120, 120, 120}, 1);
    for (auto &b : boxes) {
        auto c = corners(b);
        std::vector<cv::Point> p;
        for (int i : {0, 3, 7, 4})
            p.push_back(project(c[i]));
        cv::polylines(bev, p, true, {0, 150, 255}, 2, cv::LINE_AA);
    }
    bev.copyTo(canvas(cv::Rect(0, 780, 640, 640)));
    auto mask = gt ? &gt->mask : nullptr;
    occ_panel("OCC / PREDICTION", pred.occ, mask, cfg, view3d)
        .copyTo(canvas(cv::Rect(640, 780, 640, 640)));
    occ_panel(gt ? "OCC / GROUND TRUTH" : "OCC / GT UNAVAILABLE",
              gt ? gt->labels : std::vector<uint8_t>(), mask, cfg, view3d)
        .copyTo(canvas(cv::Rect(1280, 780, 640, 640)));
    text(canvas,
         "BEV +x forward/up, +y left | input, inference, postprocessing and rendering on board",
         {20, 1450}, .55, {80, 80, 80});
    if (!cv::imwrite(path, canvas))
        throw std::runtime_error("Cannot save image " + path);
}
