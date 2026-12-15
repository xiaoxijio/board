#include "ot_avp_npu_rts.h"
#include "platform_utils.h"
#include "json.hpp"
using Json = nlohmann::json;
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <memory>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

using Clock = std::chrono::steady_clock;
static double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}
static void check(int code, const char *what) {
    if (code) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(code));
}
static void mkdirs(const std::string &path) {
    for (size_t i = 1; i <= path.size(); i++)
        if (i == path.size() || path[i] == '/') {
            std::string p = path.substr(0, i);
            if (!p.empty() && mkdir(p.c_str(), 0775) && errno != EEXIST)
                throw std::runtime_error("mkdir failed: " + p);
        }
}
static std::string join(const std::string &a, const std::string &b) {
    if (b.empty() || b[0] == '/') return b;
    return a + "/" + b;
}
static std::vector<char> read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read " + path);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
}
static std::vector<std::string> read_list(const std::string &path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot read " + path);
    std::vector<std::string> r;
    std::string line;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty() && line[0] != '#') r.push_back(line);
    }
    return r;
}
static void write_file(const std::string &path, const void *data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write " + path);
    f.write((const char *)data, bytes);
    if (!f) throw std::runtime_error("Write failed " + path);
}
static std::string base(const std::string &s) {
    auto p = s.find_last_of('/');
    return p == std::string::npos ? s : s.substr(p + 1);
}
static int type_size(ot_avp_data_type t) {
    int bits = ot_avp_npu_data_type_size(t);
    if (bits <= 0 || bits % 8) throw std::runtime_error("Unsupported tensor dtype");
    return bits / 8;
}
struct Tensor {
    void *data = nullptr;
    ot_avp_npu_shape shape{};
    ot_avp_data_type dtype{};
    uint32_t size = 0, stride = 0;
    size_t rows = 1, width = 0;
    std::string name;
    ~Tensor() { if (data) sample_avp_npu_free(data); }
    size_t bytes() const { return rows * width * type_size(dtype); }
    void describe(std::ostream &os) const {
        os << name << " shape=[";
        for (uint32_t i = 0; i < shape.dim_size; i++) os << (i ? "," : "") << shape.dims[i];
        os << "] dtype=" << int(dtype) << " stride=" << stride << " size=" << size << "\n";
    }
};

class Runner {
    bool media_ = false, init_ = false, first_ = true;
    ot_avp_handle handle_ = nullptr;
    ot_avp_npu_dataset *input_ = nullptr, *output_ = nullptr;
    std::vector<std::unique_ptr<Tensor>> in_, out_;
    unsigned cores_;
    void alloc_io(bool output) {
        uint32_t n = 0;
        if (output) check(ot_avp_npu_get_output_num(handle_, &n), "output count");
        else check(ot_avp_npu_get_input_num(handle_, &n), "input count");
        auto &v = output ? out_ : in_;
        for (uint32_t i = 0; i < n; i++) {
            auto t = std::unique_ptr<Tensor>(new Tensor);
            if (output) {
                check(ot_avp_npu_get_output_shape_by_index(handle_, i, &t->shape), "output shape");
                check(ot_avp_npu_get_output_dtype_by_index(handle_, i, &t->dtype), "output dtype");
                t->stride = ot_avp_npu_get_output_default_stride(handle_, i);
                t->size = ot_avp_npu_get_output_size_by_index(handle_, i);
                char name[1024] = {};
                check(ot_avp_npu_get_output_name_by_index(handle_, i, name, sizeof(name)), "output name");
                t->name = name;
            } else {
                check(ot_avp_npu_get_input_shape_by_index(handle_, i, &t->shape), "input shape");
                check(ot_avp_npu_get_input_dtype_by_index(handle_, i, &t->dtype), "input dtype");
                t->stride = ot_avp_npu_get_input_default_stride(handle_, i);
                t->size = ot_avp_npu_get_input_size_by_index(handle_, i);
                t->name = "input_" + std::to_string(i);
            }
            if (t->shape.dim_size == 0) throw std::runtime_error("Scalar tensor unsupported");
            t->width = t->shape.dims[t->shape.dim_size - 1];
            t->rows = 1;
            for (uint32_t d = 0; d + 1 < t->shape.dim_size; d++) t->rows *= t->shape.dims[d];
            if (t->width * type_size(t->dtype) > t->stride || t->rows * t->stride > t->size)
                throw std::runtime_error("Invalid tensor stride/size");
            check(sample_avp_npu_malloc(&t->data, t->size), "allocate tensor");
            check(ot_avp_npu_set_buffer(output ? output_ : input_, i, (ot_u8 *)t->data, 0,
                                        t->size, t->stride), "set buffer");
            v.push_back(std::move(t));
        }
    }
public:
    Runner(const std::string &model, unsigned cores) : cores_(cores) {
        check(sample_avp_npu_media_system_init(), "media init"); media_ = true;
        ot_avp_npu_config c{};
        c.core_ids = cores;
        c.log_level = 3;
        check(ot_avp_npu_init(&c), "npu init"); init_ = true;
        check(ot_avp_npu_load_model(model.c_str(), &handle_), "load model");
        uint32_t ni = 0, no = 0;
        check(ot_avp_npu_get_input_num(handle_, &ni), "input count");
        check(ot_avp_npu_get_output_num(handle_, &no), "output count");
        std::cout << "model inputs=" << ni << " outputs=" << no << " cores=" << cores << "\n";
        input_ = ot_avp_npu_create_input_dataset(handle_);
        output_ = ot_avp_npu_create_output_dataset(handle_);
        if (!input_ || !output_) throw std::runtime_error("create datasets failed");
        alloc_io(false); alloc_io(true);
    }
    ~Runner() {
        if (input_) ot_avp_npu_destroy_dataset(input_);
        if (output_) ot_avp_npu_destroy_dataset(output_);
        in_.clear(); out_.clear();
        if (handle_) ot_avp_npu_unload_model(handle_);
        if (init_) ot_avp_npu_deinit();
        if (media_) sample_avp_npu_media_system_deinit();
    }
    void descriptors() {
        std::cout << "-- inputs --\n"; for (auto &t : in_) t->describe(std::cout);
        std::cout << "-- outputs --\n"; for (auto &t : out_) t->describe(std::cout);
    }
    void feed(const std::string &frame, const std::vector<std::string> &files) {
        if (files.size() != in_.size())
            throw std::runtime_error("inputs.txt count mismatch: " + std::to_string(files.size()) +
                                     " vs " + std::to_string(in_.size()));
        for (size_t i = 0; i < in_.size(); i++) {
            auto &t = *in_[i];
            auto bytes = read_file(join(frame, files[i]));
            size_t es = type_size(t.dtype);
            if (bytes.size() != t.rows * t.width * es)
                throw std::runtime_error("input size mismatch for " + files[i] + ": " +
                                         std::to_string(bytes.size()) + " expected " +
                                         std::to_string(t.rows * t.width * es));
            for (size_t r = 0; r < t.rows; r++)
                memcpy((char *)t.data + r * t.stride, bytes.data() + r * t.width * es,
                       t.width * es);
        }
    }
    void execute(unsigned warmup, unsigned repeat, std::vector<double> &times) {
        if (first_) {
            for (unsigned k = 0; k < warmup; k++)
                check(ot_avp_npu_execute(handle_, input_, output_), "warmup");
            first_ = false;
        }
        for (unsigned k = 0; k < repeat; k++) {
            double t = now_ms();
            check(ot_avp_npu_execute(handle_, input_, output_), "execute");
            times.push_back(now_ms() - t);
        }
    }
    const std::vector<std::unique_ptr<Tensor>> &outputs() const { return out_; }
    void dump(const std::string &dir) {
        for (auto &p : out_) {
            auto &t = *p;
            std::vector<char> dense(t.bytes());
            size_t es = type_size(t.dtype);
            for (size_t r = 0; r < t.rows; r++)
                memcpy(dense.data() + r * t.width * es, (char *)t.data + r * t.stride,
                       t.width * es);
            std::string safe = t.name;
            for (char &ch : safe) if (ch == '/' || ch == '\\' || ch == ' ') ch = '_';
            write_file(join(dir, safe + ".bin"), dense.data(), dense.size());
        }
    }
};

static const cv::Vec3b palette[] = {
    {0,0,0},{144,128,112},{60,20,220},{80,127,255},{0,158,255},{70,150,233},
    {99,61,255},{230,0,0},{79,79,47},{0,140,255},{71,99,255},{191,207,0},
    {75,0,175},{75,0,75},{60,180,112},{135,184,222},{0,175,0},{251,249,248}};

static std::vector<float> dense_float(const Tensor &t) {
    std::vector<float> r(t.rows * t.width);
    for (size_t i = 0; i < r.size(); i++) {
        size_t row = i / t.width, col = i % t.width;
        if (t.dtype == OT_AVP_DTYPE_F32)
            r[i] = ((const float *)((char *)t.data + row * t.stride))[col];
        else
            throw std::runtime_error("Expected F32 output " + t.name);
    }
    return r;
}
static std::vector<int32_t> dense_int(const Tensor &t) {
    std::vector<int32_t> r(t.rows * t.width);
    for (size_t i = 0; i < r.size(); i++) {
        size_t row = i / t.width, col = i % t.width;
        if (t.dtype == OT_AVP_DTYPE_INT32)
            r[i] = ((const int32_t *)((char *)t.data + row * t.stride))[col];
        else if (t.dtype == OT_AVP_DTYPE_F32)
            r[i] = (int32_t)((const float *)((char *)t.data + row * t.stride))[col];
        else
            throw std::runtime_error("Unsupported label dtype " + std::to_string(int(t.dtype)));
    }
    return r;
}
static const cv::Vec3b class_rgb[18] = {
    {60,60,60}, {255,140,0}, {255,182,193}, {255,255,0}, {30,144,255},
    {0,255,255}, {189,183,107}, {255,0,0}, {255,255,204}, {205,133,63},
    {147,112,219}, {255,0,255}, {169,169,169}, {128,0,128}, {0,255,0},
    {245,245,245}, {0,128,0}, {30,34,40}};
static const char *class_names[18] = {
    "others", "barrier", "bicycle", "bus", "car", "construction_vehicle",
    "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
    "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade",
    "vegetation", "free"};
static cv::Scalar class_bgr(int c) {
    if (c < 0 || c > 17) c = 0;
    return cv::Scalar(class_rgb[c][2], class_rgb[c][1], class_rgb[c][0]);
}
struct VBox {
    float x, y, z, w, l, h, yaw, score;
    int cls, qidx;
    bool gt;
};
static std::vector<VBox> decode_boxes(const Tensor *logits, const Tensor *boxes,
                                      const Tensor *quality, float score_thresh,
                                      int max_boxes) {
    std::vector<VBox> out;
    if (!logits || !boxes || logits->shape.dim_size != 3 || boxes->shape.dim_size != 3)
        return out;
    int q = logits->shape.dims[1], c = logits->shape.dims[2];
    auto l = dense_float(*logits), b = dense_float(*boxes);
    auto qt = quality ? dense_float(*quality) : std::vector<float>();
    for (int i = 0; i < q; i++) {
        const float *v = &b[i * 11];
        float w = std::exp(v[3]), l2 = std::exp(v[4]), h = std::exp(v[5]);
        if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]) ||
            !std::isfinite(w) || !std::isfinite(l2) || !std::isfinite(h) ||
            std::abs(v[0]) > 80 || std::abs(v[1]) > 80 ||
            w <= 0 || l2 <= 0 || h <= 0 || w > 40 || l2 > 40 || h > 20)
            continue;
        float qs = 1.f;
        if (quality && qt.size() >= size_t(q) * 2)
            qs = 1.f / (1.f + std::exp(-qt[i * 2]));
        // Detection is per-query argmax over classes (not one box per class).
        int best_k = 0;
        float best_logit = l[i * c];
        for (int k = 1; k < c; k++)
            if (l[i * c + k] > best_logit) { best_logit = l[i * c + k]; best_k = k; }
        float score = (1.f / (1.f + std::exp(-best_logit))) * qs;
        if (score < score_thresh) continue;
        out.push_back({v[0], v[1], v[2], w, l2, h,
                       std::atan2(v[6], v[7]), score, best_k, i, false});
    }
    std::sort(out.begin(), out.end(), [](const VBox &a, const VBox &b) {
        return a.score > b.score;
    });
    if (max_boxes > 0 && out.size() > size_t(max_boxes)) out.resize(max_boxes);
    return out;
}
static void box_corners(const VBox &o, double corners[8][3]) {
    static const double cn[8][3] = {
        {-0.5,-0.5,-0.5}, {-0.5,-0.5, 0.5}, {-0.5, 0.5, 0.5}, {-0.5, 0.5,-0.5},
        { 0.5,-0.5,-0.5}, { 0.5,-0.5, 0.5}, { 0.5, 0.5, 0.5}, { 0.5, 0.5,-0.5}};
    double c = std::cos(o.yaw), s = std::sin(o.yaw);
    for (int k = 0; k < 8; k++) {
        double x = cn[k][0] * o.w, y = cn[k][1] * o.l, z = cn[k][2] * o.h;
        corners[k][0] = o.x + c * x - s * y;
        corners[k][1] = o.y + s * x + c * y;
        corners[k][2] = o.z + z;
    }
}
static void draw_ego_car(cv::Mat &img, cv::Point center, double ppm) {
    int half_w = std::max(6, int(1.0 * ppm));
    int half_l = std::max(12, int(2.1 * ppm));
    cv::Rect body(center.x - half_w, center.y - half_l, 2 * half_w, 2 * half_l);
    cv::rectangle(img, body, {28, 30, 220}, cv::FILLED, cv::LINE_AA);
    cv::rectangle(img, body, {20, 20, 120}, 1, cv::LINE_AA);
    cv::rectangle(img, {center.x - half_w * 2 / 3, center.y - half_l * 2 / 3,
                        half_w * 4 / 3, half_l * 2 / 5},
                  {70, 70, 70}, cv::FILLED, cv::LINE_AA);
    cv::rectangle(img, {center.x - half_w * 2 / 3, center.y + half_l / 4,
                        half_w * 4 / 3, half_l / 4},
                  {70, 70, 70}, cv::FILLED, cv::LINE_AA);
}
static void draw_bev_box(cv::Mat &img, const VBox &o, double ppm, cv::Point center,
                         bool is_gt) {
    double corners[8][3];
    box_corners(o, corners);
    auto project = [&](int k) {
        return cv::Point(int(std::lround(center.x + corners[k][0] * ppm)),
                         int(std::lround(center.y - corners[k][1] * ppm)));
    };
    const int footprint[5] = {0, 3, 7, 4, 0};
    std::vector<cv::Point> poly;
    for (int k : footprint) poly.push_back(project(k));
    cv::Scalar col = is_gt ? cv::Scalar(245, 245, 245) : class_bgr(o.cls);
    cv::polylines(img, poly, false, col, is_gt ? 2 : 2, cv::LINE_AA);
    if (!is_gt) {
        cv::Mat overlay = img.clone();
        cv::fillConvexPoly(overlay, poly, col, cv::LINE_AA);
        cv::addWeighted(overlay, 0.22, img, 0.78, 0, img);
    }
    cv::Point front((project(7).x + project(4).x) / 2, (project(7).y + project(4).y) / 2);
    cv::Point rear((project(0).x + project(3).x) / 2, (project(0).y + project(3).y) / 2);
    cv::line(img, front, rear, col, 2, cv::LINE_AA);
}
static cv::Mat bev_panel(const std::vector<VBox> &boxes, const std::vector<VBox> &gt,
                         int size) {
    cv::Mat img(size, size, CV_8UC3, cv::Scalar(30, 34, 40));
    const double xlim = 51.2;
    const double ppm = size / (2.0 * xlim);
    cv::Point center(size / 2, size / 2);
    for (int i = 0; i <= 4; i++) {
        int x = int(i * size / 4.0);
        cv::line(img, {x, 0}, {x, size - 1}, {48, 52, 58}, 1, cv::LINE_AA);
        cv::line(img, {0, x}, {size - 1, x}, {48, 52, 58}, 1, cv::LINE_AA);
    }
    for (int m = 12; m <= 51; m += 13) {
        cv::circle(img, center, int(m * ppm), {62, 66, 72}, 1, cv::LINE_AA);
        cv::putText(img, std::to_string(m) + "m", {center.x + 4, center.y - int(m * ppm)},
                    cv::FONT_HERSHEY_SIMPLEX, .35, {140, 140, 140}, 1, cv::LINE_AA);
    }
    draw_ego_car(img, center, ppm);
    for (auto &o : gt) draw_bev_box(img, o, ppm, center, true);
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto &o = boxes[i];
        draw_bev_box(img, o, ppm, center, false);
        if (i < 12) {
            cv::Point p(int(std::lround(center.x + o.x * ppm)),
                        int(std::lround(center.y - o.y * ppm)));
            char txt[96];
            std::snprintf(txt, sizeof(txt), "%s %.2f", class_names[o.cls], o.score);
            cv::putText(img, txt, {p.x + 4, p.y - 4}, cv::FONT_HERSHEY_SIMPLEX,
                        .32, class_bgr(o.cls), 1, cv::LINE_AA);
        }
    }
    draw_ego_car(img, center, ppm);
    return img;
}
static cv::Mat occ_panel(const std::vector<int> &labels, int dz, int h, int w,
                         const std::vector<uint8_t> &mask, int size) {
    cv::Mat img(size, size, CV_8UC3, cv::Scalar(30, 34, 40));
    static const int prio[18] = {16,4,6,3,1,3,5,0,7,4,3,8,10,9,11,12,13,30};
    cv::Point center(size / 2, size / 2);
    double cell = double(size) / std::max(h, w);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int best = 17;
            for (int z = 0; z < dz; z++) {
                size_t idx = (size_t(z) * h + y) * w + x;
                if (idx >= labels.size()) continue;
                if (!mask.empty() && idx < mask.size() && !mask[idx]) continue;
                int c = labels[idx];
                if (c >= 0 && c < 18 && prio[c] < prio[best]) best = c;
            }
            if (best == 17) continue;
            // Template: +x forward is up, +y left is left.
            double cx = center.x - (y + 0.5 - h / 2.0) * cell;
            double cy = center.y - (x + 0.5 - w / 2.0) * cell;
            int half = std::max(1, int(std::ceil(cell / 2.0)));
            cv::rectangle(img, {int(std::lround(cx - half)), int(std::lround(cy - half))},
                          {int(std::lround(cx + half)), int(std::lround(cy + half))},
                          class_bgr(best), cv::FILLED);
        }
    }
    cv::rectangle(img, {0, 0}, {size - 1, size - 1}, {62, 66, 72}, 1, cv::LINE_AA);
    return img;
}
static void fill_box_faces(cv::Mat &canvas, const std::array<cv::Point,8> &p,
                           const bool ok[8], cv::Scalar col) {
    static const int faces[6][4] = {{0,1,2,3},{4,5,6,7},{0,1,5,4},
                                    {1,2,6,5},{2,3,7,6},{3,0,4,7}};
    cv::Mat overlay = canvas.clone();
    for (auto &f : faces) {
        if (!ok[f[0]] || !ok[f[1]] || !ok[f[2]] || !ok[f[3]]) continue;
        std::vector<cv::Point> poly = {p[f[0]], p[f[1]], p[f[2]], p[f[3]]};
        cv::fillConvexPoly(overlay, poly, col, cv::LINE_AA);
    }
    cv::addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas);
}
static void draw_projected_boxes(cv::Mat &canvas, int slot, const std::vector<VBox> &boxes,
                                 const std::vector<VBox> &gt, const float *P,
                                 const cv::Mat &raw, int baseY) {
    const int panelW = 640, panelH = 360;
    int ox = (slot % 3) * panelW, oy = baseY + (slot / 3) * panelH;
    double resize = 704.0 / std::max(1, raw.cols);
    double resizedH = std::max(1.0, raw.rows * resize);
    double cropTop = std::max(0.0, resizedH - 256.0);
    auto project = [&](double x, double y, double z, cv::Point &p) -> bool {
        double u = P[0]*x + P[1]*y + P[2]*z + P[3];
        double v = P[4]*x + P[5]*y + P[6]*z + P[7];
        double w = P[8]*x + P[9]*y + P[10]*z + P[11];
        if (w <= 0.1) return false;
        double mx = u / w, my = v / w;
        if (!std::isfinite(mx) || !std::isfinite(my)) return false;
        double dx = mx * (panelW / 704.0);
        double dy = (my + cropTop) * (panelH / resizedH);
        if (dx < -500 || dx > panelW + 500 || dy < -500 || dy > panelH + 500) return false;
        p = {ox + int(std::lround(dx)), oy + int(std::lround(dy))};
        return true;
    };
    static const int edges[12][2] = {{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},
                                     {0,4},{1,5},{2,6},{3,7}};
    auto draw_one = [&](const VBox &o, bool is_gt) {
        double corners[8][3];
        box_corners(o, corners);
        std::array<cv::Point,8> p;
        bool ok[8] = {};
        for (int k = 0; k < 8; k++)
            ok[k] = project(corners[k][0], corners[k][1], corners[k][2], p[k]);
        bool any = false;
        for (bool v : ok) any = any || v;
        if (!any) return;
        cv::Scalar col = is_gt ? cv::Scalar(245,245,245) : class_bgr(o.cls);
        if (!is_gt) fill_box_faces(canvas, p, ok, col);
        for (auto &e : edges) {
            if (!ok[e[0]] || !ok[e[1]]) continue;
            cv::Point a = p[e[0]] - cv::Point(ox, oy), b = p[e[1]] - cv::Point(ox, oy);
            if (!cv::clipLine(cv::Size(panelW, panelH), a, b)) continue;
            cv::line(canvas, a + cv::Point(ox, oy), b + cv::Point(ox, oy), col,
                     is_gt ? 1 : 2, cv::LINE_AA);
        }
    };
    for (auto &o : gt) draw_one(o, true);
    for (auto &o : boxes) draw_one(o, false);
}
static void draw_legend(cv::Mat &canvas, int x, int y, int width) {
    int cols = 9, cellW = width / cols, rowH = 24;
    for (int c = 0; c < 17; c++) {
        int row = c / cols, col = c % cols;
        int px = x + col * cellW, py = y + row * rowH;
        cv::rectangle(canvas, {px, py + 4}, {px + 14, py + 18}, class_bgr(c), cv::FILLED);
        cv::putText(canvas, class_names[c], {px + 19, py + 17},
                    cv::FONT_HERSHEY_SIMPLEX, .38, {210, 210, 210}, 1, cv::LINE_AA);
    }
}
static std::vector<VBox> read_gt(const cv::Mat &unused) { (void)unused; return {}; }
static void visualize_combined(const std::string &frame_dir, const std::string &data_root,
                               const std::vector<std::unique_ptr<Tensor>> &outputs,
                               const std::string &path, bool show_gt,
                               float score_thresh, int max_boxes) {
    const Tensor *lg = nullptr, *bx = nullptr, *qt = nullptr, *occ = nullptr;
    for (auto &p : outputs) {
        if (p->name == "det_logits") lg = p.get();
        if (p->name == "det_boxes") bx = p.get();
        if (p->name == "det_quality") qt = p.get();
        if (p->name == "occ_label") occ = p.get();
    }
    auto boxes = decode_boxes(lg, bx, qt, score_thresh, max_boxes);
    std::vector<VBox> gt;
    int frame_index = 0, hist = 0;
    try {
        std::ifstream f(join(frame_dir, "meta.json"));
        if (f) {
            Json meta; f >> meta;
            if (meta.contains("index")) frame_index = meta["index"].get<int>();
            std::vector<std::string> images;
            if (meta.contains("images") && meta["images"].is_array())
                for (auto &v : meta["images"]) images.push_back(v.get<std::string>());
            if (show_gt && meta.contains("gt_boxes") && meta["gt_boxes"].is_array() &&
                meta.contains("gt_labels") && meta["gt_labels"].is_array()) {
                auto &gb = meta["gt_boxes"]; auto &gl = meta["gt_labels"];
                for (size_t i = 0; i < gb.size() && i < gl.size(); i++) {
                    auto a = gb[i];
                    if (!a.is_array() || a.size() < 7) continue;
                    VBox b{};
                    b.x = a[0].get<float>(); b.y = a[1].get<float>(); b.z = a[2].get<float>();
                    b.w = a[3].get<float>(); b.l = a[4].get<float>(); b.h = a[5].get<float>();
                    b.yaw = a[6].get<float>(); b.score = 1.f; b.cls = gl[i].get<int>();
                    b.qidx = int(i); b.gt = true;
                    gt.push_back(b);
                }
            }
            auto pbytes = read_file(join(frame_dir, "projection_mat.bin"));
            auto vbytes = read_file(join(frame_dir, "history_valid.bin"));
            std::vector<int> gt_occ;
            std::vector<uint8_t> occ_mask, gt_mask;
            int occ_dz = 0, occ_h = 0, occ_w = 0;
            if (occ) {
                occ_dz = occ->shape.dims[1];
                occ_h = occ->shape.dims[2];
                occ_w = occ->shape.dims[3];
                size_t expected = size_t(occ_dz) * occ_h * occ_w;
                try {
                    auto raw = read_file(join(frame_dir, "occ_gt.bin"));
                    if (raw.size() == expected)
                        gt_occ.assign(raw.begin(), raw.end());
                } catch (...) {}
                try {
                    auto raw = read_file(join(frame_dir, "occ_mask.bin"));
                    if (raw.size() == expected) occ_mask.assign(raw.begin(), raw.end());
                } catch (...) {}
            }
            if (vbytes.size() >= 4) hist = (*(const float *)vbytes.data() > .5f);
            if (pbytes.size() < 6 * 16 * 4)
                throw std::runtime_error("projection_mat.bin too small");
            const float *P = (const float *)pbytes.data();
            const int order[6] = {2, 0, 1, 5, 3, 4};
            const char *names[6] = {"CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
                                    "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"};
            const int headerH = 36, panelW = 640, panelH = 360;
            const int camsY = headerH, gap = 24, bottomTitle = 34, panel = 600, legendH = 62;
            int bottomY = camsY + 2 * panelH + gap + bottomTitle;
            int canvasW = 3 * panelW;
            int totalPanelsW = 3 * panel + 2 * gap;
            int panelsLeft = (canvasW - totalPanelsW) / 2;
            int canvasH = bottomY + panel + legendH;
            cv::Mat canvas(canvasH, canvasW, CV_8UC3, cv::Scalar(24, 27, 32));
            char title[512];
            std::snprintf(title, sizeof(title),
                          "SparseDrive d8 / ORTM | frame %d | hist %d | pred top%zu (score>=%.2f) | GT %s",
                          frame_index, hist, boxes.size(), score_thresh, show_gt ? "on" : "off");
            cv::putText(canvas, title, {14, 25}, cv::FONT_HERSHEY_SIMPLEX, .62,
                        {235, 235, 235}, 1, cv::LINE_AA);
            for (int slot = 0; slot < 6; slot++) {
                int cam = order[slot];
                cv::Mat raw, im;
                if (cam >= 0 && cam < int(images.size())) {
                    std::string rel = images[cam];
                    if (rel.find("./data/nuscenes/") == 0) rel = rel.substr(16);
                    else if (rel.find("data/nuscenes/") == 0) rel = rel.substr(14);
                    raw = cv::imread(join(data_root, rel), cv::IMREAD_COLOR);
                    if (!raw.empty()) cv::resize(raw, im, {panelW, panelH});
                }
                if (im.empty()) {
                    raw = cv::Mat(panelH, panelW, CV_8UC3, cv::Scalar(40, 44, 50));
                    im = raw.clone();
                }
                int ox = (slot % 3) * panelW, oy = camsY + (slot / 3) * panelH;
                im.copyTo(canvas(cv::Rect(ox, oy, panelW, panelH)));
                draw_projected_boxes(canvas, slot, boxes, gt, P + cam * 16, raw, camsY);
                // draw_projected_boxes uses slot 0 origin; redraw with offset support below.
                cv::rectangle(canvas, {ox, oy}, {ox + 270, oy + 30}, {0,0,0}, cv::FILLED);
                cv::putText(canvas, names[slot], {ox + 8, oy + 22},
                            cv::FONT_HERSHEY_SIMPLEX, .62, {245,245,245}, 1, cv::LINE_AA);
            }
            int titleY = camsY + 2 * panelH + gap + 20;
            cv::putText(canvas, show_gt ? "Detection BEV / ORTM pred (color), GT (white)"
                                        : "Detection BEV / ORTM predictions (colored)",
                        {panelsLeft + 4, titleY}, cv::FONT_HERSHEY_SIMPLEX, .52,
                        {235,235,235}, 1, cv::LINE_AA);
            cv::putText(canvas, "OCC prediction / camera-visible",
                        {panelsLeft + panel + gap + 4, titleY},
                        cv::FONT_HERSHEY_SIMPLEX, .52, {235,235,235}, 1, cv::LINE_AA);
            cv::putText(canvas, "OCC GT / camera-visible",
                        {panelsLeft + 2 * panel + 2 * gap + 4, titleY},
                        cv::FONT_HERSHEY_SIMPLEX, .52, {235,235,235}, 1, cv::LINE_AA);
            cv::Mat bev = bev_panel(boxes, gt, panel);
            cv::Mat occ_pred = cv::Mat(panel, panel, CV_8UC3, cv::Scalar(30,34,40));
            cv::Mat occ_gtm = cv::Mat(panel, panel, CV_8UC3, cv::Scalar(30,34,40));
            if (occ) {
                auto pred = dense_int(*occ);
                occ_pred = occ_panel(pred, occ_dz, occ_h, occ_w, occ_mask, panel);
                if (!gt_occ.empty())
                    occ_gtm = occ_panel(gt_occ, occ_dz, occ_h, occ_w, occ_mask, panel);
            }
            bev.copyTo(canvas(cv::Rect(panelsLeft, bottomY, panel, panel)));
            occ_pred.copyTo(canvas(cv::Rect(panelsLeft + panel + gap, bottomY, panel, panel)));
            occ_gtm.copyTo(canvas(cv::Rect(panelsLeft + 2 * panel + 2 * gap,
                                           bottomY, panel, panel)));
            draw_legend(canvas, 12, bottomY + panel + 6, canvasW - 24);
            cv::rectangle(canvas, {0, 0}, {canvasW - 1, canvasH - 1}, {50,54,60}, 1);
            cv::imwrite(path, canvas);
        }
    } catch (const std::exception &e) {
        std::cerr << "visualization warning: " << e.what() << "\n";
    }
}


int main(int argc, char **argv) {
    std::string model, frame, manifest, out = "result", data_root = "/tmp/3090/datasets/nuscenes";
    unsigned warmup = 0, repeat = 1, cores = 2;
    bool draw_vis = true, save_raw = false, show_gt = false;
    float score_thresh = 0.01f;
    int max_boxes = 60;
    try {
        for (int i = 1; i < argc; i++) {
            std::string f = argv[i];
            if (f == "--no-vis") { draw_vis = false; continue; }
            if (f == "--save-raw") { save_raw = true; continue; }
            if (f == "--show-gt") { show_gt = true; continue; }
            if (f == "-h" || f == "--help") {
                std::cout << "sample_sparse --model MODEL --frame FRAME_DIR --out DIR "
                             "[--warmup N --repeat N --cores N] [--no-vis] [--save-raw] "
                             "[--show-gt] [--score-thresh F] [--max-boxes N]\n"
                             "or --manifest frames.txt (one frame directory per line)\n";
                return 0;
            }
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + f);
            std::string v = argv[++i];
            if (f == "--model") model = v;
            else if (f == "--frame") frame = v;
            else if (f == "--manifest") manifest = v;
            else if (f == "--out") out = v;
            else if (f == "--data-root") data_root = v;
            else if (f == "--warmup") warmup = std::stoul(v);
            else if (f == "--repeat") repeat = std::stoul(v);
            else if (f == "--cores") cores = std::stoul(v);
            else if (f == "--score-thresh") score_thresh = std::stof(v);
            else if (f == "--max-boxes") max_boxes = std::stoi(v);
            else throw std::runtime_error("unknown option " + f);
        }
        if (model.empty() || (frame.empty() == manifest.empty()))
            throw std::runtime_error("use exactly one of --frame or --manifest, and --model");
        if (!repeat) throw std::runtime_error("repeat must be positive");
        mkdirs(out);
        std::vector<std::string> frames = manifest.empty() ? std::vector<std::string>{frame}
                                                           : read_list(manifest);
        Runner runner(model, cores);
        std::ofstream report(out + "/run.txt");
        report << "model=" << model << "\nframe_count=" << frames.size() << "\n";
        for (size_t i = 0; i < frames.size(); i++) {
            const auto &dir = frames[i];
            std::string dst = manifest.empty() ? out : out + "/frame_" + std::to_string(i);
            if (draw_vis || save_raw) mkdirs(dst);
            auto files = read_list(join(dir, "inputs.txt"));
            double t_pre = now_ms();
            runner.feed(dir, files);
            double preprocess_ms = now_ms() - t_pre;
            std::vector<double> times;
            runner.execute(warmup, repeat, times);
            double inference_ms = 0;
            for (double x : times) inference_ms += x;
            inference_ms /= times.size();
            double t_post = now_ms();
            if (save_raw) runner.dump(dst);
            std::vector<double> sorted = times;
            std::sort(sorted.begin(), sorted.end());
            double mean = inference_ms;
            const Tensor *occ = nullptr, *lg = nullptr, *bx = nullptr, *qt = nullptr;
            for (auto &p : runner.outputs()) {
                if (p->name == "occ_label") occ = p.get();
                if (p->name == "det_logits") lg = p.get();
                if (p->name == "det_boxes") bx = p.get();
                if (p->name == "det_quality") qt = p.get();
            }
            if (draw_vis)
                visualize_combined(dir, data_root, runner.outputs(), dst + "/vis.jpg",
                                   show_gt, score_thresh, max_boxes);
            double postprocess_ms = now_ms() - t_post;
            double total_ms = preprocess_ms + inference_ms + postprocess_ms;
            report << "frame=" << i << " dir=" << dir
                   << " preprocess_ms=" << preprocess_ms
                   << " inference_ms=" << mean
                   << " postprocess_ms=" << postprocess_ms
                   << " total_ms=" << total_ms
                   << " inference_min_ms=" << sorted.front()
                   << " inference_max_ms=" << sorted.back() << "\n";
            std::cout << "frame " << i << " preprocess=" << preprocess_ms
                      << " ms inference=" << mean << " ms postprocess=" << postprocess_ms
                      << " ms total=" << total_ms << " ms\n";
        }
        report.close();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
