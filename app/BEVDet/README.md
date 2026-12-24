# BEVDet r1 + FlashOCC 板端部署（LQ560ProV200，v2 高速版）

本目录是 ep1 `r1`（BEVDet 检测 + FlashOCC 占用，单帧联合模型）在 LQ560ProV200
板端的 C++ 部署工程。参考 SDK 文档以及 `app/vision_bev/mod/bevdet`、
`app/vision_occ/flashocc`、`app/det_occ` 实现。所有推理、后处理、验证指标、计时与
可视化数据都在板端 C++ 进程内完成；3090 只负责交叉编译、NFS 挂载、几何 bin 的一次性
预计算和最终 HTML 生成。

> 旧版（5 输入 `ends/rank_starts` + CumSum + 图内 ArgMax int32）已完全移除，不兼容。

## 1. v2 关键改动与性能（先看这里）

板端实测（LQ560ProV200，单核 `--cores 0`，`--mode validate --preload 1`，39 帧 scene-0268）：

| 项目 | 优化前（v1） | 当前（v2） | 说明 |
|---|---:|---:|---|
| 纯 NPU 执行 `execute_sync_probe_ms` | 147 ms | **75.7 ms** | 分块体素池化（取消 CumSum）+ occ_logits 量化 U8 输出（CPU argmax） |
| 预处理 `preprocess_ms` | 207 ms | **~58 ms** | 1/2 分辨率 DCT 解码（`IMREAD_REDUCED_COLOR_2`）+ resize/归一化融合 NEON 直接写入 NPU 缓存输入缓冲 |
| 输入拷贝+flush `input_copy_ms` | 4.4 ms | **~1.7 ms** | 可 cache SMR 映射 + 仅 flush 输入 |
| 输出拷贝 `output_copy_ms` | 17 ms | **~0.4 ms** | 可 cache SMR 映射 + flush/invalidate；双 slot 直接输出视图 |
| 后处理 `postprocess_ms` | ~16 ms | **~8 ms** | 顺序平面 NEON occ argmax ~3.3ms；检测阈值预筛 decode 1.8ms；NMS 1.3~2.5ms |
| 稳态流水线 `pipeline_mean_ms` | 394 ms | **~78.6 ms**（median 约 77–78ms，p95 约 92ms） | 双缓冲 `trigger/wait` 异步 NPU + CPU 前后处理重叠 + 2 帧预取 |

- v2 分块体素池化：`CHUNK_SIZE=16`、`CHUNK_CAP=16496`、`N_PAD=263936`；
  每个体素的点按 16 个一块 `ReduceSum` 后 `ScatterND(reduction="add")` 累加。
  消除了全长 `CumSum=[184320,64]`（板端单独 54ms，且把量化尺度拉到 87.9 导致 INT8
  精度从 occ mIoU 28 掉到 9；v2 尺度恢复为 ReduceSum/ScatterND ≈0.291）。
- 其它板端针对性优化：occ argmax 由按块跨 18 个 16KB 平面随机读改为**顺序平面 max/idx
  归约 + NEON**（21ms→3.3ms）；检测解码只对 `logit > logit(score_thr)` 候选做
  top-k/sort（4ms→1.9ms）；SMR 缓冲使用 `cached=OT_TRUE` 映射并显式
  `ot_smr_flush_cache`（输出拷贝 17ms→0.4ms）；输入图片/几何/GT 2 帧异步预取；
  NPU 双 slot `ot_avp_npu_trigger/wait` 异步执行与 CPU 预处理/后处理重叠。
- occ 输出由图内 ArgMax int32 标签改为 **Quantized UINT8 `occ_logits [1,16,18,128,128]`**
  （4.7MB，OMG `outputs` 配置），CPU 上做 18 类 argmax（uint8 单调比较，与图内 ArgMax
  结果 100% 一致），省掉 NPU ArgMax 约 20ms。

## 2. 目录结构

```text
app/BEVDet/
├── main.cpp                 # 主流程：异步双缓冲流水线、2 帧预取、验证/可视化/HTML/自定义图像
├── bevdet.h                 # 结构体/接口声明
├── npu_runner.cpp           # SDK 封装：双 slot 输入输出缓冲、可 cache SMR、异步 trigger/wait
├── preprocess.cpp           # 1/2 DCT 解码 + Pillow 兼容 bicubic + 融合 NEON 归一化直写 NPU 缓冲
├── postprocess.cpp          # 检测阈值预筛解码 + rotate NMS + 并行 occ_logits argmax
├── ground_truth.cpp         # Occ3D labels.npz 读取/裁剪
├── detection_metrics.cpp    # nuScenes 检测 mAP/NDS 指标
├── visualization.cpp        # 板端 OpenCV 拼图（6 相机 + BEV + OCC 3D/bev）
├── r1.json                  # 模型输入输出、预处理/解码/OCC 参数
├── models/r1.ortm           # v2 ORTM（23.7MB）
├── dataset_index.jsonl      # 6019 帧 val 元数据（图像/标定/检测 GT）
├── pack_chunk_bins.py       # 3090：由原始几何 bin 转分块紧凑 bin BDBIN002（全量约 104s）
├── prepare_bins.py          # 3090：由 dataset_index 计算原始几何 bin（一次性，已有结果可跳过）
├── make_html.py             # 3090：由板端 --mode html 结果生成可视化 HTML（复用训练 visualize_ckpt 模板）
├── 00_build.sh              # 3090 交叉编译
├── 01_run_board.sh          # 板端运行入口
├── 02_mount_board.sh        # 板端挂载 3090 NFS 到 /tmp/3090
├── sample_bevdet_occ        # aarch64 可执行文件
└── results_board/           # 板端结果与 HTML（写入 3090 NFS）
```

## 3. 模型接口（v2，已冻结）

| 输入 | ONNX dtype | ORTM dtype | shape | 说明 |
|---|---|---|---|---|
| `img` | float32 | F32 | `[6,3,256,704]` | 六路相机（FL,F,FR,BL,B,BR）归一化后 NCHW |
| `ranks_depth` | int32 | F32（数值为整数） | `[263936]` | 分块深度索引；补位 249216（图内零行） |
| `ranks_feat` | int32 | F32 | `[263936]` | 分块特征行索引；板端由 ranks_depth 推导：`(v/41536)*704+v%704` |
| `chunk_voxel` | int32 | F32 | `[16496]` | 分块体素编号；补位 16384 |

| 输出 | ORTM dtype | shape | 说明 |
|---|---|---|---|
| `reg/height/dim/rot/vel/heatmap` | F32 | 见 r1.json | 检测头 |
| `occ_logits` | **UINT8** | `[1,16,18,128,128]` | 18 类 logits 量化值（monotonic），板端 CPU argmax 得到类别标签 |

检测解码参数：`pc_range=[-51.2,-51.2]`、`out_size_factor=8`、`voxel_size=[0.1,0.1]`、
`post_center_range=±61.2/±10`、`score_threshold=0.1`、rotate NMS 0.2。
占用 GT 裁剪 `[36:164,36:164]`（128×128×16，±25.6m@0.4m）。

## 4. 几何 bin（BDBIN002 分块紧凑格式）

每个 token 一个 bin（板端默认 `/tmp/3090/datasets/bevdet_r1_chunk_bins/<token>.bin`，
3090 上即 `/home/fjm/tong/datasets/bevdet_r1_chunk_bins/<token>.bin`，全量 6019 帧
已生成，2.32 GiB，平均 414 KB/帧）：

```text
header 32B: magic="BDBIN002", uint32 n_chunks, len_rd_comp, len_cv_comp, reserved[3]
payload: zlib(int32 ranks_depth[:n_chunks*16] 原始字节)
         zlib(int32 delta(chunk_voxel[:n_chunks]))
```

板端读取后在内存中补齐 `N_PAD=263936` / `C_CAP=16496`：
- `ranks_depth` 补 249216（图内追加的零 depth 行索引）；
- `ranks_feat` 由公式直接推导（补位自动得到 4224）；
- `chunk_voxel` 补 16384（ScatterND dummy 行）。
- 生成命令（3090，一次性，全量 6019 约 104s）：
  ```bash
  python pack_chunk_bins.py \
      --src-dir /home/fjm/tong/datasets/bevdet_r1_bins_raw \
      --dst-dir /home/fjm/tong/datasets/bevdet_r1_chunk_bins \
      --workers 8
  ```
  原始几何 bin 已在 `bevdet_r1_bins_raw/`（由 `prepare_bins.py` 生成）；只测少量帧时
  可用 `--tokens token1 token2 ...` 只转换指定帧。

## 5. 交叉编译与板端运行

```bash
# 3090
cd /home/fjm/tong/sdk/main/component/media/npu/samples/app/BEVDet
bash 00_build.sh          # aarch64 交叉编译 Release (-O3)

# 板端（ssh d，root/root；重启后先挂载 3090）
sh /tmp/3090/sdk/main/component/media/npu/samples/app/BEVDet/02_mount_board.sh
cd /tmp/3090/sdk/main/component/media/npu/samples/app/BEVDet
```

### 5.1 少量帧/场景验证（推荐先测）

```bash
# 一个场景全部帧（预加载到内存，只测计算流水线；不依赖当前 NFS 带宽）
sh 01_run_board.sh --mode validate --manifest dataset_index.jsonl \
    --scene scene-0268 --eval-partial-det --preload 1 --warmup 3

# 流式验证（2 帧异步预取图片/几何/GT，真实 NFS 验证流程）
sh 01_run_board.sh --mode validate --manifest dataset_index.jsonl \
    --limit 10 --eval-partial-det --warmup 3 --out results_board/test10

# 同步模式（纯 stage 计时：preprocess / execute / postprocess 分开累加，不重叠）
sh 01_run_board.sh --mode validate --manifest dataset_index.jsonl \
    --limit 10 --eval-partial-det --warmup 3 --preload 1 --async 0
```

- 默认 `--async 1`：双缓冲流水线，`pipeline_ms` 为相邻帧完成间隔（稳态每帧时延）；
  `execute_sync_probe_ms` 为启动时一次同步执行测得的纯 NPU 时间；
  `execute_mean_ms` 为异步 trigger→wait 返回墙钟（包含被 CPU 预处理重叠的窗口）。
- `--preload 1`：启动前把所选帧的图片字节、几何缓冲、GT 全部读入内存，帧计时不含 NFS
  I/O（适合测真实部署计算耗时；帧数多时注意内存，6019 帧不能全量预加载）。
- 默认 `--preload 0`：2 帧异步预取（`std::async` 读 6 路图 + 几何 bin + GT），
  与当前帧 CPU/NPU 重叠；全量 val 时 NFS 带宽（约 10MB/s，图片+几何约 1.27MB/帧）
  可能成为吞吐瓶颈（约 130ms/帧），这是验证用文件 I/O，非板端部署路径。
- 子集默认跳过官方检测指标，`--eval-partial-det` 强制算子集 mAP/NDS（标记 partial）。
- 全量验证（6019 帧，用户自跑）：
  ```bash
  sh 01_run_board.sh --mode validate --manifest dataset_index.jsonl \
      --warmup 5 --out results_board/r1_full
  ```
  输出目录 `results_board/r1_full/<时间戳_PID>/`：`metrics.json`（全量时含 detection
  mAP/NDS 与 occ mIoU）、`speed.json`、`timings.csv`、`detections.jsonl`、
  `run_metadata.json`、`occ_confusion.json`。

### 5.2 板端网页可视化（与训练 `visualize_ckpt.py` 同款 HTML）

板端 `--mode html` 在正常推理的同时把每帧预测占用标签写入 `occ_pred/<token>.bin`
（262144 字节，x-major `[x][y][dz]`）；3090 上用 `make_html.py` 读取
`detections.jsonl`、`occ_pred/*.bin`、`dataset_index.jsonl`、原图和 GT `labels.npz`，
复用训练仓库 `ep1_tools/visualize_ckpt.py` 的 HTML 模板生成自包含离线回放页
（6 相机投影框、BEV ±51.2m 检测、占用预测/GT ±25.6m、播放/阈值控制）：

```bash
# 板端：选定场景或帧数生成 html 数据
sh 01_run_board.sh --mode html --manifest dataset_index.jsonl \
    --scene scene-0268 --preload 1 --warmup 3 --out results_board/v2_html_s0268

# 3090（bevdet 环境）
cd /home/fjm/tong/sdk/main/component/media/npu/samples/app/BEVDet
conda activate bevdet
python make_html.py --results results_board/v2_html_s0268 \
    --index dataset_index.jsonl --out results_board/r1_scene0268.html
```

已生成示例：`results_board/r1_scene0268.html`（39 帧，13.1 MiB，来自 `results_board/r1_html_scene0268/`）。
> `--mode html` 每帧还会把 `occ_pred/<token>.bin` 写到 NFS，`pipeline_ms` 会包含该写盘
> 时间（约 100ms），性能数字请以 `--mode validate` 的结果为准。
`--results` 也可以传父目录，会自动取最新 `时间戳_PID/` 子目录。

板端 OpenCV 拼图模式仍保留：`--mode visualize --limit 1 --out results_board/vis` 生成
`<token>.jpg`（6 相机检测投影 + BEV + OCC 3D/俯视，`--occ-view bev` 切换）。

### 5.3 自定义六图推理（固定标定）

```bash
sh 01_run_board.sh --mode infer \
  --images FL.jpg F.jpg FR.jpg BL.jpg B.jpg BR.jpg \
  --geometry-bin /tmp/3090/datasets/bevdet_r1_chunk_bins/<token>.bin \
  --out results_board/custom
```

## 6. 预处理说明（为什么更快/精度如何）

- 解码：`cv::IMREAD_REDUCED_COLOR_2`（JPEG 1/2 DCT 缩放，1600×900 → 800×450）再 resize，
  相比全分辨率解码+resize 省一半以上时间；resize + 归一化融合，NEON `vld3q_u8` 解交织 +
  float 乘加，直接写入 NPU 输入缓冲（可 cache SMR 映射）；`--mode html/validate`
  不写中间 float vector。
- `r1.json`：`"decode_scale": 2`、`"resize_filter": "bicubic"`。实测同模型 40 帧：
  - 半分辨率 bicubic：mAP 0.1626 / NDS 0.1535 / occ mIoU 21.88
  - 全分辨率 bicubic：mAP 0.1541 / NDS 0.1458 / occ mIoU 21.87（精度无显著差异，速度差约 2 倍）
  - 半分辨率 bilinear：mAP 0.1165 / NDS 0.1434 / occ mIoU 19.98（检测明显掉点，**不采用**）
- 16-bit/bit-exact 说明：与训练 `PrepareImageInputs` 的全分辨率 Pillow bicubic 逐位一致
  已不再作为约束（1/2 解码本身不同）；验证指标以同模型对比为准。

## 7. 精度现状与量化标定（先看“partial 子集 vs 全量”的说明）

### 7.1 关于板端“mAP 0.15”和 pth 全量“mAP 0.28”

板端验证脚本默认按 `--scene/--limit` 只跑少量帧；此时 `metrics.json` 标记 `scope=partial`，
只在选中帧上按 10 个检测类求平均 AP。早期 6 个场景子集（scene-0268/0269/0270/0278/0552/0912，
共 240 帧）没有出现 truck/bus/trailer/construction_vehicle 等类，缺失类 AP 记为 0，因此子集 mAP
天然只有约 0.15，**不能直接和 pth 全量 6019 帧官方 val 的 0.2805 / occ 30.85 对比**。

同一批帧、同一评估实现下 board INT8 ORTM 与 PyTorch FP32 的对照（pth 框来自
`val/r1/bbox/pts_bbox/results_nusc.json`；指标用与板端 C++ 等价的评估代码计算）：

| 子集 | board INT8 mAP / NDS | pth FP32 mAP / NDS | occ mIoU board / pth |
|---|---:|---:|---:|
| scene-0268（39 帧） | 0.1582 / 0.1484 | 0.1556 / 0.1466 | 21.55 / 21.74 |
| scene-0269（40 帧） | 0.1894 / 0.2170 | 0.1999 / 0.2609 | 23.52 / — |
| scene-0913（40 帧，类别齐全） | 0.3144 / 0.4191 | 0.3212 / 0.4263 | 39.40 / — |
| 6 场景平均（240 帧） | 0.1546 / 0.1902 | 0.1567 / 0.2004 | 27.33 / — |
| 全量 6019 帧官方 val | 待用户全量运行 | 0.2805 / 0.3805 | 30.85 |

- 评估实现本身已校验：把板端 `detection_metrics.cpp` 的算法用 Python 复现后，对 pth 全量
  6019 帧预测计算得到 mAP=0.28046、NDS=0.38050，与官方 nuScenes 评估的 0.2805/0.3805 一致。
- 结论：板端 ORTM 的检测 mAP 与 pth 在同一子集上基本一致（差异约 -0.002 ~ -0.01），
  **没有发现导出 / OMG 编译 / 板端部署中的算子计算错误**；INT8 轻微影响速度/朝向头
  （scene-0269 vel_err 0.84 vs pth 0.55，NDS 约低 0.04）。
- occ mIoU：scene-0268 板端 21.55 vs pth 21.74（-0.19）；6 场景 partial 27.33 低于全量
  pth 30.85 主要来自场景子集分布差异，不是算子错误。
- 旧 v1 INT8 全量 6019 帧曾为 mAP 0.0338 / NDS 0.1126 / occ mIoU 9.23，来自全长 CumSum
  的量化尺度 87.9；v2 分块池化已消除该问题。

### 7.2 量化/校准实验（4 输入接口不变）

| 方案 | scene-0268 mAP / NDS / occ mIoU | 纯执行 execute_sync_probe_ms | 说明 |
|---|---:|---:|---|
| 4 帧 MaxMin（`models/r1.ortm`，最终采用） | 0.1582 / 0.1484 / 21.55 | 75.65 ms | 速度最快，与 pth 子集指标一致 |
| 4 帧 percentile 0.99999 | 0.1583 / 0.1479 / 19.41 | 82.0 ms | 尺度更细但截断异常值，occ 更差且更慢 |
| 4 帧 MaxMin + Mul/Reshape_2/ReduceSum/ScatterND FP16 | 0.1581 / 0.1479 / 19.71 | 94.5 ms | OMG FP16 路径更慢，精度无收益 |
| 32 帧 MaxMin | 0.1507 / 0.1950 / 27.81（6 场景平均） | — | 与 4 帧差异在噪声级，编译约 10 分钟，未采用 |
| 全局 S16 | 精度崩坏 | 199 ms | S16 路径不可用 |

- 最终 4 帧 MaxMin ORTM 的 OMG 量化尺度：`/Mul_new_tensor_res` scale=0.0871 zp=-5；
  `/ReduceSum_output_0`、`/ScatterND_output_0` scale=0.1952 zp=-5；`occ_logits` scale=0.2332 zp=74（U8 输出）。
- 输入接口 v2 已冻结（4 输入 + 7 输出，`occ_logits` UINT8）；重新校准/重编 ORTM 只需替换
  `models/r1.ortm`，不需重算 chunk bin。

## 8. 计时字段（timings.csv / speed.json）

| 字段 | 含义 |
|---|---|
| `geometry_read_ms` | 预取线程读 BDBIN002 + zlib 解压 + 推导填充耗时（preload 模式为启动前读入的内存值；流水线中与其它工作重叠） |
| `image_read_decode_ms` | 6 路 JPEG 半分辨率解码（从预取内存 `cv::imdecode`） |
| `image_resize_ms` | 融合 resize + 归一化（含写 NPU 输入缓冲；`image_normalize_ms=0`） |
| `preprocess_ms` | decode + resize/normalize 总墙钟 |
| `input_copy_ms` | 3 个几何输入拷贝 + 所有输入缓冲 SMR cache flush |
| `execute_sync_probe_ms` | 启动时一次同步 NPU 执行的纯执行时间（纯推理参考） |
| `execute_mean_ms` | 异步流水线 trigger→wait 返回墙钟（包含与 CPU 预处理重叠窗口） |
| `output_copy_ms` | 输出缓冲 SMR flush/invalidate（直接零拷贝视图） |
| `postprocess_ms` | 输出校验 + 检测解码 + rotate NMS + occ_logits CPU argmax |
| `output_validation/detection_decode/detection_nms/occ_decode` | 后处理分项 |
| `pipeline_mean/median/p95_ms` | 相邻帧完成的墙钟间隔（稳态每帧端到端时延）；`async=0` 时为单帧墙钟 |
| `frame_ms` | 与 pipeline 相同口径（HTML/可视化输出写盘等额外工作不在性能计时内，见各模式） |
| `pipeline_fps` / `model_fps` | 1000/pipeline_mean / 1000/execute_sync_probe |

> `PC process wall time` 仅出现在 3090 OMG perf 仿真报告里，是 PC 工具墙钟，不是板端时延。
> 板端 `results_board/*/speed.json` 的数值全部来自板端实测。
