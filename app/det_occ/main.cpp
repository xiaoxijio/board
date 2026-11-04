#include "det_occ.h"
#include "detection_metrics.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>
#include <signal.h>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
static volatile sig_atomic_t stopped = 0;
static void interrupt(int) {
    stopped = 1;
}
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
int main(int argc, char **argv) {
    signal(SIGINT, interrupt);
    signal(SIGTERM, interrupt);
    std::string report_path;
    try {
        std::string model = "../../data/models/g6.ortm", config = "g6.json",
                    manifest = "dataset_index.jsonl", root = "/tmp/3090/datasets/nuscenes",
                    mode = "validate", out = "results_board", scene, gtpath;
        std::array<std::string, 6> images{};
        unsigned warmup = 5, repeat = 1, cores = 2;
        int limit = 0, start = 0, every = 1, preprocess_threads = 3;
        double score = .3;
        bool custom = false, view3d = true, dump = false, partialdet = false, legacy = false;
        for (int i = 1; i < argc; i++) {
            std::string flag = argv[i];
            if (flag == "--help" || flag == "-h") {
                std::cout << "Board C++ Det/OCC\n  --mode validate|visualize|infer --model MODEL "
                             "--config g6.json\n  --manifest dataset_index.jsonl --data-root "
                             "DATASET --limit N --start N\n  --images FL F FR BL B BR [--gt "
                             "labels.npz]\n  --out DIR --warmup N --repeat N --cores 0|1|2|3\n  "
                             "--scene NAME --every N --score-thr F --occ-view 3d|bev\n  --dump-raw "
                             "--eval-partial-det --det-json-center gravity|reference\n"
                             "  --preprocess-threads 1..6 (default 3)\n";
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
                else
                    throw std::runtime_error("Unknown argument " + flag);
            }
        }
        if (!repeat || every < 1 || cores > 3 || score < 0 || score > 1 || preprocess_threads < 1 ||
            preprocess_threads > 6 ||
            (mode != "validate" && mode != "visualize" && mode != "infer"))
            throw std::runtime_error("Invalid options");
        Json cfg = readjson(config), header;
        cfg["preprocess_threads"] = preprocess_threads;
        cv::setNumThreads(1);
        std::ifstream dataset;
        if (!custom) {
            dataset.open(manifest);
            if (!dataset)
                throw std::runtime_error(
                    "Dataset index missing. Run metadata-only prepare_index.py once on 3090, or "
                    "supply --images with six original JPEG/PNG files.");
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
                         {"index_header", header},
                         {"geometry", "Fixed geometry baked into ORTM"}};
        report_path = out + "/run_metadata.json";
        save_json(report_path, metadata);
        std::cout << "BOARD EXECUTION: " << system.machine << " host=" << system.nodename
                  << " pid=" << getpid() << "\nResults: " << out << std::endl;
        NpuRunner runner(model, cfg, cores);
        metadata["model_outputs"] = runner.descriptors();
        save_json(out + "/run_metadata.json", metadata);
        std::ofstream csv(out + "/timings.csv"), detections(out + "/detections.jsonl");
        if (!csv || !detections)
            throw std::runtime_error("Cannot create output files");
        csv << "index,token,preprocess_ms,execute_mean_ms,input_copy_ms,output_copy_ms,postprocess_"
               "ms,gt_read_ms,render_ms,frame_ms,image_read_decode_ms,image_resize_ms,image_"
               "normalize_ms,output_validation_ms,detection_decode_ms,detection_nms_ms,occ_argmax_"
               "ms\n";
        uint64_t hist[18][18] = {};
        std::vector<double> execs, frame_times, pre_times, post_times, read_decode_times,
            resize_times, normalize_times, validation_times, detection_decode_times, nms_times,
            argmax_times;
        std::vector<EvalBox> gt_boxes, pred_boxes;
        int index = -1, done = 0, evaluated = 0;
        bool have_det_gt = false, failed = false;
        std::string error;
        try {
            while (!stopped) {
                Frame frame;
                if (custom) {
                    if (done)
                        break;
                    frame.token = "custom";
                    frame.scene = "custom";
                    frame.images = images;
                    frame.gt = gtpath;
                    index = 0;
                } else {
                    std::string line;
                    if (!std::getline(dataset, line))
                        break;
                    index++;
                    if (index < start || (index - start) % every)
                        continue;
                    frame.meta = Json::parse(line);
                    frame.token = frame.meta["token"];
                    frame.scene = frame.meta["scene"];
                    if (!scene.empty() && scene != frame.scene)
                        continue;
                    frame.gt = join(root, frame.meta.value("gt", std::string()));
                    for (int c = 0; c < 6; c++)
                        frame.images[c] = join(
                            root,
                            frame.meta["cams"][cfg["cameras"][c].get<std::string>()]["data_path"]
                                .get<std::string>());
                }
                if (limit && done >= limit)
                    break;
                double begin = now_ms();
                Timings timing;
                std::array<cv::Mat, 6> originals;
                auto input = preprocess(frame.images, cfg, originals, &timing);
                timing.preprocess = now_ms() - begin;
                auto values = runner.execute(input, warmup, repeat, timing);
                double after = now_ms();
                auto prediction = decode(values, runner.names(), cfg, &timing);
                timing.postprocess = now_ms() - after;
                GroundTruth gt;
                bool hasgt = !frame.gt.empty();
                if (hasgt) {
                    double t = now_ms();
                    gt = load_gt(frame.gt, cfg);
                    timing.read_gt = now_ms() - t;
                    if (gt.labels.size() != prediction.occ.size())
                        throw std::runtime_error("GT/output shape mismatch");
                    for (size_t p = 0; p < gt.labels.size(); p++)
                        if (gt.mask[p])
                            hist[gt.labels[p]][prediction.occ[p]]++;
                    evaluated++;
                }
                Json record = {
                    {"token", frame.token}, {"index", index}, {"boxes", boxjson(prediction)}};
                if (frame.meta.contains("det_gt")) {
                    have_det_gt = true;
                    auto g = ground_truth_detection(frame, cfg, index);
                    gt_boxes.insert(gt_boxes.end(), g.begin(), g.end());
                    auto p = prediction_global(frame, prediction, cfg, index, legacy);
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
                    render(frame, prediction, hasgt ? &gt : nullptr, originals, cfg,
                           out + "/" + frame.token + ".jpg", score, view3d);
                    timing.render = now_ms() - t;
                }
                if (dump) {
                    auto names = runner.names();
                    for (size_t k = 0; k < values.size(); k++) {
                        std::ofstream f(out + "/raw/" + frame.token + "_" + names[k] + ".bin",
                                        std::ios::binary);
                        f.write((const char *)values[k].data(), values[k].size() * 4);
                        if (!f)
                            throw std::runtime_error("Raw dump failed");
                    }
                    std::ofstream f(out + "/raw/" + frame.token + "_input.bin", std::ios::binary);
                    f.write((const char *)input.data(), input.size() * 4);
                }
                double total = now_ms() - begin;
                execs.insert(execs.end(), timing.execute.begin(), timing.execute.end());
                pre_times.push_back(timing.preprocess);
                post_times.push_back(timing.postprocess);
                read_decode_times.push_back(timing.image_read_decode);
                resize_times.push_back(timing.image_resize);
                normalize_times.push_back(timing.image_normalize);
                validation_times.push_back(timing.output_validation);
                detection_decode_times.push_back(timing.detection_decode);
                nms_times.push_back(timing.detection_nms);
                argmax_times.push_back(timing.occ_argmax);
                frame_times.push_back(total);
                done++;
                csv << index << ',' << frame.token << ',' << timing.preprocess << ','
                    << average(timing.execute) << ',' << timing.input_copy << ','
                    << timing.output_copy << ',' << timing.postprocess << ',' << timing.read_gt
                    << ',' << timing.render << ',' << total << ',' << timing.image_read_decode
                    << ',' << timing.image_resize << ',' << timing.image_normalize << ','
                    << timing.output_validation << ',' << timing.detection_decode << ','
                    << timing.detection_nms << ',' << timing.occ_argmax << '\n';
                csv.flush();
                std::cout << "frame=" << done << " index=" << index
                          << " preprocess=" << timing.preprocess
                          << " ms execute=" << average(timing.execute)
                          << " ms post=" << timing.postprocess << " ms total=" << total << " ms"
                          << " [read_decode=" << timing.image_read_decode
                          << " resize=" << timing.image_resize
                          << " normalize=" << timing.image_normalize << " ms]"
                          << " [check=" << timing.output_validation
                          << " det_decode=" << timing.detection_decode
                          << " nms=" << timing.detection_nms << " argmax=" << timing.occ_argmax
                          << " ms]" << std::endl;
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
                      {"model_fps", execs.empty() ? 0 : 1000 / average(execs)},
                      {"preprocess_mean_ms", average(pre_times)},
                      {"preprocess_threads", preprocess_threads},
                      {"image_read_decode_mean_ms", average(read_decode_times)},
                      {"image_resize_mean_ms", average(resize_times)},
                      {"image_normalize_mean_ms", average(normalize_times)},
                      {"postprocess_mean_ms", average(post_times)},
                      {"output_validation_mean_ms", average(validation_times)},
                      {"detection_decode_mean_ms", average(detection_decode_times)},
                      {"detection_nms_mean_ms", average(nms_times)},
                      {"occ_argmax_mean_ms", average(argmax_times)},
                      {"frame_mean_ms", average(frame_times)},
                      {"frame_fps", frame_times.empty() ? 0 : 1000 / average(frame_times)},
                      {"note", "All stages run in this board process. frame_ms includes GT "
                               "reading/rendering and repeats; first frame also includes warmup."}};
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
        if (!done)
            throw std::runtime_error("No frames selected");
        return stopped ? 130 : 0;
    } catch (const std::exception &e) {
        if (!report_path.empty())
            try {
                auto state = readjson(report_path);
                state["status"] = "failed";
                state["error"] = e.what();
                save_json(report_path, state);
            } catch (...) {
            }
        std::cerr << "det_occ: " << e.what() << std::endl;
        return 1;
    }
}
