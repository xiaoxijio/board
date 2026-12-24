#include "bevdet.h"
#include "detection_metrics.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <iostream>
#include <mutex>
#include <numeric>
#include <signal.h>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <thread>
#include <unistd.h>
#include "zlib.h"

static volatile sig_atomic_t stopped = 0;
static void interrupt(int) { stopped = 1; }
static void mkdirs(const std::string &path) {
    for (size_t i = 1; i <= path.size(); i++)
        if (i == path.size() || path[i] == '/') {
            auto p = path.substr(0, i);
            if (!p.empty() && mkdir(p.c_str(), 0775) && errno != EEXIST)
                throw std::runtime_error("mkdir failed: " + p);
        }
}
static std::string join(const std::string &root, const std::string &path) {
    return path.empty() || path[0] == '/' ? path : root + "/" + path;
}
static Json readjson(const std::string &p) {
    std::ifstream f(p);
    if (!f)
        throw std::runtime_error("Cannot read " + p);
    Json j;
    f >> j;
    return j;
}
static double average(const std::vector<double> &x) {
    return x.empty() ? 0 : std::accumulate(x.begin(), x.end(), 0.) / x.size();
}
static double quantile(std::vector<double> x, double q) {
    if (x.empty())
        return 0;
    std::sort(x.begin(), x.end());
    double p = q * (x.size() - 1);
    size_t a = size_t(p), b = std::min(a + 1, x.size() - 1);
    return x[a] + (x[b] - x[a]) * (p - a);
}
static Json boxjson(const Prediction &p) {
    Json r = Json::array();
    for (auto &b : p.boxes)
        r.push_back({{"box", b.v}, {"score", b.score}, {"label", b.label}});
    return r;
}
static void zlib_uncompress(const uint8_t *src, size_t src_len, void *dst, size_t dst_len) {
    static void *lib = dlopen("libz.so.1", RTLD_NOW);
    static auto fn = lib ? (int (*)(unsigned char *, unsigned long *, const unsigned char *,
                                    unsigned long))dlsym(lib, "uncompress")
                         : nullptr;
    if (!fn)
        throw std::runtime_error("Board libz.so.1 uncompress unavailable");
    unsigned long out_len = dst_len;
    if (fn((unsigned char *)dst, &out_len, src, src_len) != 0 || out_len != dst_len)
        throw std::runtime_error("geometry bin zlib decompress failed");
}

// 读取分块体素池化紧凑几何 bin（BDBIN002）
static void read_geometry_bin(const std::string &path,
                              std::vector<std::vector<float>> &buffers,
                              const std::map<std::string, int> &idx) {
    if (path.empty())
        throw std::runtime_error("Missing geometry bin path");
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot read geometry bin " + path);
    std::vector<uint8_t> blob((std::istreambuf_iterator<char>(f)), {});
    if (blob.size() < 32 || std::memcmp(blob.data(), "BDBIN002", 8) != 0)
        throw std::runtime_error("Geometry bin is not BDBIN002: " + path);
    uint32_t hdr[6];
    std::memcpy(hdr, blob.data() + 8, sizeof(hdr));
    const uint32_t n_chunks = hdr[0], len_rd = hdr[1], len_cv = hdr[2];
    if (blob.size() != 32 + size_t(len_rd) + size_t(len_cv))
        throw std::runtime_error("Invalid chunk geometry bin size " + path);
    constexpr int G = 16, BEV_N = 128 * 128;
    constexpr int N_ALL = 6 * 59 * 16 * 44;
    constexpr int FEAT_HW = 704;
    auto &rd = buffers.at(idx.at("ranks_depth"));
    auto &rf = buffers.at(idx.at("ranks_feat"));
    auto &cv = buffers.at(idx.at("chunk_voxel"));
    const size_t n_pad = rd.size();
    if (rf.size() != n_pad || n_chunks > cv.size() || n_pad != size_t(cv.size()) * G)
        throw std::runtime_error("Geometry input sizes mismatch for " + path);
    if (n_chunks == 0)
        throw std::runtime_error("Empty chunk geometry bin " + path);
    std::vector<int32_t> rd_i(size_t(n_chunks) * G), dcv(n_chunks);
    const uint8_t *p = blob.data() + 32;
    zlib_uncompress(p, len_rd, rd_i.data(), rd_i.size() * 4);
    zlib_uncompress(p + len_rd, len_cv, dcv.data(), dcv.size() * 4);
    const size_t n_rd = rd_i.size();
    for (size_t i = 0; i < n_rd; ++i) {
        const int32_t v = rd_i[i];
        rd[i] = float(v);
        // ranks_feat 由 ranks_depth 精确推导；DEPTH_ZERO=249216 自动得到 4224
        rf[i] = float((v / (59 * FEAT_HW)) * FEAT_HW + (v % FEAT_HW));
    }
    for (size_t i = n_rd; i < n_pad; ++i) {
        rd[i] = float(N_ALL);
        rf[i] = float(FEAT_HW * 6);  // 4224
    }
    int64_t acc = 0;
    for (uint32_t i = 0; i < n_chunks; ++i) {
        acc += dcv[i];
        cv[i] = float(int32_t(acc));
    }
    for (size_t i = n_chunks; i < cv.size(); ++i)
        cv[i] = float(BEV_N);
}
static std::vector<uint8_t> read_file_bytes(const std::string &path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("Cannot open image " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw std::runtime_error("fstat failed " + path);
    }
    std::vector<uint8_t> buf(size_t(st.st_size));
    size_t off = 0;
    while (off < buf.size()) {
        ssize_t n = read(fd, buf.data() + off, buf.size() - off);
        if (n <= 0) {
            close(fd);
            throw std::runtime_error("read failed " + path);
        }
        off += size_t(n);
    }
    close(fd);
    return buf;
}
struct FrameData {
    Frame frame;
    int index = -1;
    bool hasgt = false;
    std::array<std::vector<uint8_t>, 6> image_bytes;
    std::vector<std::vector<float>> geometry;
    GroundTruth gt;
    double geom_read_ms = 0, gt_read_ms = 0;
};
static std::vector<std::vector<float>> make_geometry_buffers(const Json &cfg,
                                                             std::map<std::string, int> &idx) {
    std::vector<std::vector<float>> buffers;
    idx.clear();
    for (auto &n : cfg["geometry_inputs"]) {
        const std::string name = n.get<std::string>();
        size_t sz = 1;
        for (auto &d : cfg["inputs"][name])
            sz *= d.get<size_t>();
        idx[name] = int(buffers.size());
        buffers.emplace_back(sz);
    }
    return buffers;
}
static FrameData load_frame_data(Frame frame, int index, const Json &cfg) {
    FrameData fd;
    fd.frame = std::move(frame);
    fd.index = index;
    fd.hasgt = !fd.frame.gt.empty();
    // 6 路 jpg 并行读取（NFS 延迟/带宽受限时比顺序快）
    std::vector<std::thread> th;
    std::exception_ptr err;
    std::mutex err_mutex;
    for (int i = 0; i < 6; i++)
        th.emplace_back([&, i] {
            try {
                fd.image_bytes[i] = read_file_bytes(fd.frame.images[i]);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mutex);
                if (!err)
                    err = std::current_exception();
            }
        });
    for (auto &t : th)
        t.join();
    if (err)
        std::rethrow_exception(err);
    double t = now_ms();
    std::map<std::string, int> idx;
    fd.geometry = make_geometry_buffers(cfg, idx);
    read_geometry_bin(fd.frame.geometry, fd.geometry, idx);
    fd.geom_read_ms = now_ms() - t;
    if (fd.hasgt) {
        t = now_ms();
        fd.gt = load_gt(fd.frame.gt, cfg);
        fd.gt_read_ms = now_ms() - t;
    }
    return fd;
}
struct Pending {
    FrameData fd;
    std::array<cv::Mat, 6> originals;
    Timings timing;
    double begin = 0;
    bool ready = false;
};

int main(int argc, char **argv) {
    signal(SIGINT, interrupt);
    signal(SIGTERM, interrupt);
    std::string report_path;
    try {
        std::string model = "models/r1.ortm", config = "r1.json",
                    manifest = "dataset_index.jsonl", root = "/tmp/3090/datasets/nuscenes",
                    bins_root = "/tmp/3090/datasets/bevdet_r1_chunk_bins",
                    mode = "validate", out = "results_board", scene, gtpath, geometry_bin;
        std::array<std::string, 6> images{};
        unsigned warmup = 5, repeat = 1, cores = 0;
        int limit = 0, start = 0, every = 1, preprocess_threads = 6;
        double score = .3;
        bool custom = false, view3d = true, dump = false, partialdet = false, legacy = false;
        bool async_pipeline = true, preload = false;
        for (int i = 1; i < argc; i++) {
            std::string flag = argv[i];
            if (flag == "--help" || flag == "-h") {
                std::cout << "Board C++ BEVDet r1 + FlashOCC (v2 chunked pooling, async double-buffer)\n"
                             "  --mode validate|visualize|infer|html --model MODEL --config r1.json\n"
                             "  --manifest dataset_index.jsonl --data-root DATASET --bins-root DIR\n"
                             "  --limit N --start N --every N --scene NAME\n"
                             "  --images FL F FR BL B BR --geometry-bin FILE [--gt labels.npz]\n"
                             "  --out DIR --warmup N --repeat N --cores 0|1|2|3\n"
                             "  --async 0|1 (default 1) --preload 0|1 (default 0)\n"
                             "  --score-thr F --occ-view 3d|bev --dump-raw --eval-partial-det\n"
                             "  --det-json-center gravity|reference --preprocess-threads 1..6\n";
                return 0;
            }
            if (flag == "--dump-raw") {
                dump = true;
                continue;
            }
            if (flag == "--eval-partial-det") {
                partialdet = true;
                continue;
            }
            if (flag == "--images") {
                if (i + 6 >= argc)
                    throw std::runtime_error("--images needs six original image paths");
                for (auto &p : images)
                    p = argv[++i];
                custom = true;
                continue;
            }
            if (i + 1 >= argc)
                throw std::runtime_error("Missing value for " + flag);
            std::string value = argv[++i];
            if (flag == "--model")
                model = value;
            else if (flag == "--config")
                config = value;
            else if (flag == "--manifest")
                manifest = value;
            else if (flag == "--data-root")
                root = value;
            else if (flag == "--bins-root")
                bins_root = value;
            else if (flag == "--geometry-bin")
                geometry_bin = value;
            else if (flag == "--mode")
                mode = value;
            else if (flag == "--out")
                out = value;
            else if (flag == "--scene")
                scene = value;
            else if (flag == "--gt")
                gtpath = value;
            else if (flag == "--score-thr")
                score = std::stod(value);
            else if (flag == "--occ-view") {
                if (value != "3d" && value != "bev")
                    throw std::runtime_error("Invalid OCC view");
                view3d = value == "3d";
            } else if (flag == "--det-json-center") {
                if (value != "gravity" && value != "reference")
                    throw std::runtime_error("Invalid center convention");
                legacy = value == "reference";
            } else {
                size_t used = 0;
                int n = std::stoi(value, &used);
                if (used != value.size() || n < 0)
                    throw std::runtime_error("Invalid numeric option " + flag);
                if (flag == "--warmup")
                    warmup = n;
                else if (flag == "--repeat")
                    repeat = n;
                else if (flag == "--cores")
                    cores = n;
                else if (flag == "--limit")
                    limit = n;
                else if (flag == "--start")
                    start = n;
                else if (flag == "--every")
                    every = n;
                else if (flag == "--preprocess-threads")
                    preprocess_threads = n;
                else if (flag == "--async")
                    async_pipeline = n != 0;
                else if (flag == "--preload")
                    preload = n != 0;
                else
                    throw std::runtime_error("Unknown argument " + flag);
            }
        }
        if (!repeat || every < 1 || cores > 3 || score < 0 || score > 1 || preprocess_threads < 1 ||
            preprocess_threads > 6 ||
            (mode != "validate" && mode != "visualize" && mode != "infer" && mode != "html"))
            throw std::runtime_error("Invalid options");
        Json cfg = readjson(config), header;
        cfg["preprocess_threads"] = preprocess_threads;
        cfg["async"] = async_pipeline;
        cv::setNumThreads(1);
        std::ifstream dataset;
        if (!custom) {
            dataset.open(manifest);
            if (!dataset)
                throw std::runtime_error("Dataset index missing: " + manifest);
            std::string line;
            if (!std::getline(dataset, line))
                throw std::runtime_error("Empty dataset index");
            header = Json::parse(line);
            if (header.value("format", "") != "det_occ_index_v1")
                throw std::runtime_error("Unsupported index format");
        }
        auto time = std::time(nullptr);
        char stamp[64];
        std::strftime(stamp, sizeof(stamp), "%Y%m%dT%H%M%S", std::gmtime(&time));
        out += "/" + std::string(stamp) + "_" + std::to_string(getpid());
        mkdirs(out);
        if (dump)
            mkdirs(out + "/raw");
        if (mode == "html")
            mkdirs(out + "/occ_pred");
        utsname system{};
        uname(&system);
        Json metadata = {{"status", "running"},
                         {"machine", system.machine},
                         {"hostname", system.nodename},
                         {"pid", getpid()},
                         {"model", model},
                         {"config", cfg},
                         {"cores", cores},
                         {"warmup", warmup},
                         {"repeat", repeat},
                         {"mode", mode},
                         {"async", async_pipeline},
                         {"preload", preload},
                         {"index_header", header},
                         {"bins_root", bins_root},
                         {"geometry", "Dynamic per-frame chunk geometry bins BDBIN002 "
                                      "(ranks_depth/ranks_feat/chunk_voxel)"}};
        report_path = out + "/run_metadata.json";
        save_json(report_path, metadata);
        std::cout << "BOARD EXECUTION: " << system.machine << " host=" << system.nodename
                  << " pid=" << getpid() << "\nResults: " << out << std::endl;

        // ---------------- 帧元数据读取（流式）与研究用预加载 ----------------
        int manifest_index = -1;
        bool custom_emitted = false;
        auto read_next_frame = [&](Frame &f, int &idx) -> bool {
            if (custom) {
                if (custom_emitted)
                    return false;
                custom_emitted = true;
                idx = 0;
                f.token = "custom";
                f.scene = "custom";
                f.images = images;
                f.gt = gtpath;
                f.geometry = geometry_bin;
                return true;
            }
            std::string line;
            while (std::getline(dataset, line)) {
                manifest_index++;
                if (manifest_index < start || (manifest_index - start) % every)
                    continue;
                f = Frame();
                f.meta = Json::parse(line);
                f.token = f.meta["token"];
                f.scene = f.meta["scene"];
                if (!scene.empty() && scene != f.scene)
                    continue;
                f.gt = join(root, f.meta.value("gt", std::string()));
                f.geometry = f.meta.contains("geometry_bin")
                                 ? join(bins_root, f.meta["geometry_bin"].get<std::string>())
                                 : bins_root + "/" + f.token + ".bin";
                for (int c = 0; c < 6; c++)
                    f.images[c] = join(
                        root,
                        f.meta["cams"][cfg["cameras"][c].get<std::string>()]["data_path"]
                            .get<std::string>());
                idx = manifest_index;
                return true;
            }
            return false;
        };
        // FrameData 提供器：preload=1 时启动前全部读入内存；否则 2 帧预取异步加载
        std::vector<FrameData> preloaded;
        std::deque<std::future<FrameData>> job_queue;
        int enqueued = 0;
        bool have_more = true;
        auto enqueue_one = [&]() -> bool {
            if (!have_more)
                return false;
            if (limit && enqueued >= limit) {
                have_more = false;
                return false;
            }
            Frame f;
            int idx = -1;
            if (!read_next_frame(f, idx)) {
                have_more = false;
                return false;
            }
            enqueued++;
            if (preload) {
                preloaded.push_back(load_frame_data(std::move(f), idx, cfg));
            } else {
                job_queue.push_back(std::async(std::launch::async,
                                               [f, idx, cfg]() mutable {
                                                   return load_frame_data(std::move(f), idx, cfg);
                                               }));
            }
            return true;
        };
        if (preload) {
            while (enqueue_one()) {}
            if (preloaded.empty())
                throw std::runtime_error("No frames selected");
        }
        size_t preload_pos = 0;
        auto take_frame_data = [&](FrameData &fd) -> bool {
            if (preload) {
                if (preload_pos >= preloaded.size())
                    return false;
                fd = std::move(preloaded[preload_pos++]);
                return true;
            }
            while (job_queue.size() < 2 && enqueue_one()) {}
            if (job_queue.empty())
                return false;
            fd = job_queue.front().get();
            job_queue.pop_front();
            while (job_queue.size() < 2 && enqueue_one()) {}
            return true;
        };
        if (!preload)
            while (job_queue.size() < 2 && enqueue_one()) {}

        NpuRunner runner(model, cfg, cores);
        metadata["model_outputs"] = runner.descriptors();
        metadata["model_inputs"] = runner.input_descriptors();
        save_json(out + "/run_metadata.json", metadata);
        std::ofstream csv(out + "/timings.csv"), detections(out + "/detections.jsonl");
        if (!csv || !detections)
            throw std::runtime_error("Cannot create output files");
        csv << "index,token,geometry_read_ms,preprocess_ms,input_copy_ms,execute_mean_ms,"
               "output_copy_ms,postprocess_ms,render_ms,gt_read_ms,pipeline_ms,frame_ms,"
               "image_read_decode_ms,image_resize_ms,image_normalize_ms,output_validation_ms,"
               "detection_decode_ms,detection_nms_ms,occ_decode_ms\n";
        uint64_t hist[18][18] = {};
        std::vector<double> execs, wait_times, frame_times, pipeline_times, geometry_read_times,
            pre_times, post_times, input_copy_times, output_copy_times, read_decode_times,
            resize_times, normalize_times, validation_times, detection_decode_times, nms_times,
            occ_decode_times;
        std::vector<EvalBox> gt_boxes, pred_boxes;
        int done = 0, evaluated = 0;
        bool have_det_gt = false, failed = false;
        std::string error;
        double sync_probe_ms = 0;
        double timing_start = 0, prev_finish = 0;

        auto prepare_frame = [&](FrameData &&fd, int slot, Pending &pd) {
            pd = Pending();
            pd.fd = std::move(fd);
            pd.begin = now_ms();
            preprocess_into(pd.fd.image_bytes, cfg, pd.originals, runner.image_ptr(slot),
                            &pd.timing);
            pd.timing.preprocess = now_ms() - pd.begin;
            pd.timing.geometry_read = pd.fd.geom_read_ms;
            pd.timing.read_gt = pd.fd.gt_read_ms;
            runner.prepare_slot(slot, pd.fd.geometry, pd.timing);
            pd.ready = true;
        };

        auto finish_frame = [&](Pending &pd, const std::vector<OutputView> &values, int slot,
                                double wait_dt) {
            double after = now_ms();
            auto prediction = decode(values, cfg, &pd.timing);
            pd.timing.postprocess = now_ms() - after;
            if (pd.fd.hasgt) {
                if (pd.fd.gt.labels.size() != prediction.occ.size())
                    throw std::runtime_error("GT/output shape mismatch");
                for (size_t p = 0; p < pd.fd.gt.labels.size(); p++)
                    if (pd.fd.gt.mask[p])
                        hist[pd.fd.gt.labels[p]][prediction.occ[p]]++;
                evaluated++;
            }
            const Frame &frame = pd.fd.frame;
            Json record = {
                {"token", frame.token}, {"index", pd.fd.index}, {"boxes", boxjson(prediction)}};
            if (frame.meta.contains("det_gt")) {
                have_det_gt = true;
                auto g = ground_truth_detection(frame, cfg, pd.fd.index);
                gt_boxes.insert(gt_boxes.end(), g.begin(), g.end());
                auto p = prediction_global(frame, prediction, cfg, pd.fd.index, legacy);
                pred_boxes.insert(pred_boxes.end(), p.begin(), p.end());
                record["global_boxes"] = Json::array();
                for (auto &b : p)
                    record["global_boxes"].push_back({{"center", b.center},
                                                      {"size", b.size},
                                                      {"yaw", b.yaw},
                                                      {"velocity", b.velocity},
                                                      {"label", b.label},
                                                      {"score", b.score},
                                                      {"attribute", b.attribute}});
            }
            detections << record.dump() << "\n";
            if (mode == "visualize" || mode == "infer") {
                double t = now_ms();
                render(frame, prediction, pd.fd.hasgt ? &pd.fd.gt : nullptr, pd.originals, cfg,
                       out + "/" + frame.token + ".jpg", score, view3d);
                pd.timing.render = now_ms() - t;
            } else if (mode == "html") {
                std::ofstream f(out + "/occ_pred/" + frame.token + ".bin", std::ios::binary);
                f.write((const char *)prediction.occ.data(), prediction.occ.size());
                if (!f)
                    throw std::runtime_error("OCC prediction dump failed");
            }
            if (dump) {
                for (size_t k = 0; k < values.size(); k++) {
                    const std::string ext = values[k].is_int32   ? ".i32.bin"
                                            : values[k].is_uint8 ? ".u8.bin"
                                                                 : ".bin";
                    std::ofstream f(out + "/raw/" + frame.token + "_" + values[k].name + ext,
                                    std::ios::binary);
                    if (values[k].is_int32)
                        f.write((const char *)values[k].int_data(),
                                values[k].size() * sizeof(int32_t));
                    else if (values[k].is_uint8)
                        f.write((const char *)values[k].u8_data(), values[k].size());
                    else
                        f.write((const char *)values[k].data(), values[k].size() * 4);
                    if (!f)
                        throw std::runtime_error("Raw dump failed");
                }
                const float *img_in = runner.image_ptr(slot);
                std::ofstream f(out + "/raw/" + frame.token + "_input.bin", std::ios::binary);
                f.write((const char *)img_in, size_t(6) * 3 * 256 * 704 * 4);
            }
            double finish_ts = now_ms();
            double interval = prev_finish > 0 ? finish_ts - prev_finish
                                              : finish_ts - timing_start;
            prev_finish = finish_ts;
            done++;
            execs.push_back(wait_dt);
            wait_times.push_back(wait_dt);
            geometry_read_times.push_back(pd.timing.geometry_read);
            pre_times.push_back(pd.timing.preprocess);
            post_times.push_back(pd.timing.postprocess);
            input_copy_times.push_back(pd.timing.input_copy);
            output_copy_times.push_back(pd.timing.output_copy);
            read_decode_times.push_back(pd.timing.image_read_decode);
            resize_times.push_back(pd.timing.image_resize);
            normalize_times.push_back(pd.timing.image_normalize);
            validation_times.push_back(pd.timing.output_validation);
            detection_decode_times.push_back(pd.timing.detection_decode);
            nms_times.push_back(pd.timing.detection_nms);
            occ_decode_times.push_back(pd.timing.occ_decode);
            pipeline_times.push_back(interval);
            frame_times.push_back(interval);
            double total = finish_ts - pd.begin;
            csv << pd.fd.index << ',' << frame.token << ',' << pd.timing.geometry_read << ','
                << pd.timing.preprocess << ',' << pd.timing.input_copy << ',' << wait_dt << ','
                << pd.timing.output_copy << ',' << pd.timing.postprocess << ','
                << pd.timing.render << ',' << pd.timing.read_gt << ',' << interval << ','
                << total << ',' << pd.timing.image_read_decode << ',' << pd.timing.image_resize
                << ',' << pd.timing.image_normalize << ',' << pd.timing.output_validation << ','
                << pd.timing.detection_decode << ',' << pd.timing.detection_nms << ','
                << pd.timing.occ_decode << '\n';
            csv.flush();
            std::cout << "frame=" << done << " index=" << pd.fd.index
                      << " geom_read=" << pd.timing.geometry_read
                      << " ms preprocess=" << pd.timing.preprocess
                      << " ms input_copy=" << pd.timing.input_copy << " ms execute_wait=" << wait_dt
                      << " ms output_copy=" << pd.timing.output_copy
                      << " ms postprocess=" << pd.timing.postprocess << " ms interval=" << interval
                      << " ms total=" << total << " ms"
                      << " [decode=" << pd.timing.image_read_decode
                      << " resize+norm=" << pd.timing.image_resize << " ms]"
                      << " [check=" << pd.timing.output_validation
                      << " det_decode=" << pd.timing.detection_decode
                      << " nms=" << pd.timing.detection_nms << " occ_decode=" << pd.timing.occ_decode
                      << " ms]" << std::endl;
        };

        try {
            FrameData fd0;
            if (!take_frame_data(fd0))
                throw std::runtime_error("No frames selected");
            Pending pend;
            prepare_frame(std::move(fd0), 0, pend);
            if (async_pipeline) {
                // 用 slot0 已写入的输入做 warmup + 一次同步探测（测量纯 NPU 执行时间）
                Timings probe;
                auto geom = pend.fd.geometry;
                auto probe_views = runner.execute_sync(0, geom, warmup, 1, probe);
                (void)probe_views;
                sync_probe_ms = probe.execute.empty() ? 0 : probe.execute[0];
                timing_start = now_ms();
                runner.trigger(0);
                int run_slot = 0;
                while (!stopped) {
                    FrameData fd;
                    if (!take_frame_data(fd))
                        break;
                    int slot = 1 - run_slot;
                    Pending np;
                    prepare_frame(std::move(fd), slot, np);
                    double wait_dt = runner.wait_slot(run_slot);
                    auto views = runner.make_views(run_slot, pend.timing);
                    runner.trigger(slot);
                    finish_frame(pend, views, run_slot, wait_dt);
                    run_slot = slot;
                    pend = std::move(np);
                }
                double wait_dt = runner.wait_slot(run_slot);
                auto views = runner.make_views(run_slot, pend.timing);
                finish_frame(pend, views, run_slot, wait_dt);
            } else {
                // 同步模式：纯 stage 计时
                int first = 1;
                int slot = 0;
                while (!stopped) {
                    if (!first) {
                        FrameData fd;
                        if (!take_frame_data(fd))
                            break;
                        prepare_frame(std::move(fd), slot, pend);
                    }
                    timing_start = pend.begin;
                    prev_finish = 0;
                    auto views =
                        runner.execute_sync(slot, pend.fd.geometry, first ? warmup : 0, repeat,
                                            pend.timing);
                    double wait_dt = average(pend.timing.execute);
                    finish_frame(pend, views, slot, wait_dt);
                    if (first) {
                        sync_probe_ms = wait_dt;
                        first = 0;
                    }
                }
            }
        } catch (const std::exception &e) {
            failed = true;
            error = e.what();
        }
        bool partial = custom || stopped || failed || done != header.value("dataset_samples", 0);
        Json metrics = {{"scope", partial ? "partial" : "full"},
                        {"evaluated_occ_samples", evaluated}};
        const char *classes[] = {"others",     "barrier",    "bicycle",
                                 "bus",        "car",        "construction_vehicle",
                                 "motorcycle", "pedestrian", "traffic_cone",
                                 "trailer",    "truck",      "driveable_surface",
                                 "other_flat", "sidewalk",   "terrain",
                                 "manmade",    "vegetation", "free"};
        double iou_sum = 0;
        int iou_n = 0;
        Json confusion = Json::array();
        for (int c = 0; c < 18; c++) {
            uint64_t row = 0, col = 0;
            Json line = Json::array();
            for (int k = 0; k < 18; k++) {
                row += hist[c][k];
                col += hist[k][c];
                line.push_back(hist[c][k]);
            }
            confusion.push_back(line);
            uint64_t uni = row + col - hist[c][c];
            metrics["occ"][classes[c]] = uni ? Json(100. * hist[c][c] / uni) : Json(nullptr);
            if (c < 17 && uni) {
                iou_sum += 100. * hist[c][c] / uni;
                iou_n++;
            }
        }
        metrics["occ"]["mIoU"] = iou_n ? Json(iou_sum / iou_n) : Json(nullptr);
        save_json(out + "/occ_confusion.json", confusion);
        if (have_det_gt && (!partial || partialdet) && !failed)
            metrics["detection"] = detection_metrics(gt_boxes, pred_boxes, cfg);
        else
            metrics["detection_status"] =
                have_det_gt ? "skipped_partial_dataset"
                            : "GT metadata not exported; use prepare_index.py --det-gt";
        save_json(out + "/metrics.json", metrics);
        Json speed = {{"samples", done},
                      {"executions", execs.size()},
                      {"execute_mean_ms", average(execs)},
                      {"execute_median_ms", quantile(execs, .5)},
                      {"execute_p95_ms", quantile(execs, .95)},
                      {"execute_sync_probe_ms", sync_probe_ms},
                      {"model_fps", sync_probe_ms > 0 ? 1000. / sync_probe_ms : 0},
                      {"geometry_read_mean_ms", average(geometry_read_times)},
                      {"preprocess_mean_ms", average(pre_times)},
                      {"preprocess_threads", preprocess_threads},
                      {"image_read_decode_mean_ms", average(read_decode_times)},
                      {"image_resize_mean_ms", average(resize_times)},
                      {"image_normalize_mean_ms", average(normalize_times)},
                      {"input_copy_mean_ms", average(input_copy_times)},
                      {"output_copy_mean_ms", average(output_copy_times)},
                      {"postprocess_mean_ms", average(post_times)},
                      {"output_validation_mean_ms", average(validation_times)},
                      {"detection_decode_mean_ms", average(detection_decode_times)},
                      {"detection_nms_mean_ms", average(nms_times)},
                      {"occ_decode_mean_ms", average(occ_decode_times)},
                      {"pipeline_mean_ms", average(pipeline_times)},
                      {"pipeline_median_ms", quantile(pipeline_times, .5)},
                      {"pipeline_p95_ms", quantile(pipeline_times, .95)},
                      {"pipeline_fps", pipeline_times.empty() ? 0 : 1000 / average(pipeline_times)},
                      {"frame_mean_ms", average(frame_times)},
                      {"frame_fps", frame_times.empty() ? 0 : 1000 / average(frame_times)},
                      {"note",
                       "async=1: double-buffer pipeline; pipeline_ms is wall time between "
                       "consecutive frame completions (steady-state per-frame latency); "
                       "preprocess runs on CPU while previous frame NPU executes. "
                       "execute_mean_ms = trigger->wait return wall (includes overlapped CPU); "
                       "execute_sync_probe_ms = pure NPU execute measured synchronously. "
                       "preprocess_ms = 1/2-DCT JPEG decode from memory + fused resize/normalize "
                       "written directly into cached NPU input buffer. async=0: synchronous stage "
                       "timings, pipeline_ms = per-frame wall."}};
        save_json(out + "/speed.json", speed);
        metadata["status"] = failed    ? "failed"
                             : stopped ? "interrupted"
                             : partial ? "partial_complete"
                                       : "complete";
        metadata["completed_samples"] = done;
        if (failed)
            metadata["error"] = error;
        save_json(out + "/run_metadata.json", metadata);
        std::cout << "\n" << metrics.dump(2) << "\n" << speed.dump(2) << std::endl;
        if (failed)
            throw std::runtime_error(error);
    } catch (const std::exception &e) {
        if (!report_path.empty()) {
            save_json(report_path, {{"status", "failed"}, {"error", e.what()}});
        }
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
