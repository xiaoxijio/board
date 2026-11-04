# LQ560ProV200 板端 Det/OCC

正式运行由板端 C++ `sample_det_occ` 完成：原图解码、预处理、ORTM 推理、检测解码/NMS、OCC argmax、GT NPZ 读取、精度统计和图片输出。PC 仅提供 NFS 文件和交叉编译。

目录已经清理，只保留正式源码、构建/运行脚本、必要库与头文件、模型配置、完整数据集索引和可执行程序。模型位于 `../../data/models/g6.ortm`、`g6_qat.ortm`，不在本目录内。

## 1. 交叉编译：3090

```bash
conda activate sdk
cd /home/fjm/tong/sdk/main/component/media/npu/samples/app/det_occ
bash 00_build.sh
```

当前 `sample_det_occ` 已编译好。若希望自己完整构建，执行上述命令即可；`build/` 会自动生成。

## 2. 数据索引：3090

**现有 `dataset_index.jsonl` 已包含全部 6019 帧及检测 GT，可直接使用，无需重新生成。**

只有更换数据集或需要重建索引时，才执行：

```bash
python prepare_index.py --det-gt --output dataset_index.jsonl
```

此脚本只将 PKL 索引和官方检测 GT 元数据整理成 JSONL，不转换图片，不转换 OCC GT，不运行模型，也不计算指标。原图仍是 JPEG/PNG，GT 仍是原始 `labels.npz`。

## 3. 挂载：板端

当前使用 `/tmp/3090`。板子重启后需要重新挂载：

```sh
mkdir -p /tmp/3090
mount -t nfs -o nolock,vers=3,tcp 10.10.10.16:/home/fjm/tong /tmp/3090
cd /tmp/3090/sdk/main/component/media/npu/samples/app/det_occ
```

如果使用 `/root/3090`，相应改变工程路径，并给运行命令加 `--data-root /root/3090/datasets/nuscenes`。

## 4. 全验证集：板端

```sh
sh 01_run_board.sh --mode validate --manifest dataset_index.jsonl \
    --model ../../data/models/g6.ortm \
    --warmup 5 --repeat 1 --out results_board/g6_full

sh 01_run_board.sh --mode validate --manifest dataset_index.jsonl \
    --model ../../data/models/g6_qat.ortm \
    --warmup 5 --repeat 1 --out results_board/g6_qat_full
```

完整验证不要加 `--limit`、`--start`、`--scene` 等子集限制。先检查前 10 帧时可加 `--limit 10`，但默认子集不计算检测指标。`--eval-partial-det` 可以显式计算子集检测指标，结果仍标记为 partial。

全部 6019 帧成功完成后，`metrics.json` 包含：

- `occ.mIoU`、各类 OCC IoU：百分比；camera visibility mask，mIoU 排除 free。
- `detection.mean_ap`：mAP，0..1；以及各类别 AP。
- `detection.nd_score`：NDS，0..1；以及检测误差项。

检测指标在所有帧推理结束后统一计算。G6 OCC GT 使用 `[36:164,36:164]` 裁剪，对应 XY ±25.6 m、16 层高度。

## 5. 可视化：板端

```sh
sh 01_run_board.sh --mode visualize --manifest dataset_index.jsonl \
    --model ../../data/models/g6.ortm --limit 1 --out results_board/visual
```

每帧生成一张合成 JPEG，包括六相机检测投影、检测 BEV、OCC 预测和 GT。`--limit 1` 生成一帧；默认三维 OCC，可用 `--occ-view bev` 切换俯视图。`--score-thr 0.3` 控制显示阈值。

直接输入六张原始图片，不需要索引或 GT：

```sh
sh 01_run_board.sh --mode infer \
    --images /path/front_left.jpg /path/front.jpg /path/front_right.jpg \
             /path/back_left.jpg /path/back.jpg /path/back_right.jpg \
    --out results_board/custom
```

顺序固定为前左、前、前右、后左、后、后右。自定义图片无标定/GT 时输出原图拼图、检测 BEV 和 OCC，不在相机图上投影检测框。代码也提供 `preprocess_frames` 接口，可供后续接入六路内存 BGR 帧；当前 CLI 不包含 RTSP 接入或视频输出。

## 输出与速度

每次执行自动创建 `--out/时间戳_PID/`，不会覆盖之前结果。板端时钟未校准时目录日期可能是 1970，但 steady_clock 计时不受影响。

| 文件 | 内容 |
|---|---|
| `metrics.json` | 精度及 partial/full 范围 |
| `occ_confusion.json` | OCC 混淆矩阵 |
| `detections.jsonl` | 逐帧检测框、类别和置信度 |
| `speed.json`、`timings.csv` | 总体/逐帧各阶段耗时 |
| `run_metadata.json` | 模型、配置、板端机器名/PID、完成帧数和运行状态 |
| `<token>.jpg` | 可视化或自定义图片推理结果 |

`execute_mean_ms` 只测同步 SDK 执行，不含预热、应用前后处理和数据拷贝；模型内部 CPU 算子包含在内。`frame_ms` 包含整帧读取、处理、GT 和可用的渲染，首帧还含预热；`--repeat N` 时包含 N 次模型执行。

默认 `--preprocess-threads 3`，可选 1..6；默认 `--cores 2`（NPU core 1），可选 0/1/2/3。之前默认核出现过一次驱动超时，core 1 已复测成功，尚未确认根因。

计时进一步拆分为图片读取/解码、缩放、归一化、输出检查、检测解码、NMS 和 OCC argmax。OCC 的有限值检查融合进 argmax。优化保留原预处理数值规则、argmax 并列选择规则和 NMS 阈值，已用小样本及边界情况验证。

`--dump-raw` 仅用于诊断，会写出较大的内存输入/输出 binary，影响完整帧计时，正常全量验证不建议开启。

## 精度约定

当前 ORTM 固定了投影几何，不会为每个数据帧更新映射；全验证集结果反映固定几何模型表现。检测默认使用 gravity center；`--det-json-center reference` 用于兼容原项目将底面中心直接用于 JSON 中心的行为。比较不同模型时应统一这个选项。
