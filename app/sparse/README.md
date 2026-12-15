# SparseDrive S7/d7/d8 ORTM 板端推理 / 可视化

本目录是最小可运行的 LQ560ProV200 板端程序：读取预先生成的 23 个 ONNX 输入
binary，加载 S7/d7/d8 的 label ORTM，执行推理并输出检测/OCC 结果和 BEV 可视化。

> 当前状态：已在板端完成单帧实测，加载 23 输入 / 7 输出。默认只输出一张
> `vis.jpg`（官方风格的六相机检测投影 + BEV 检测 + OCC）和 `run.txt`，不保存逐帧
> raw 输出；需要排查数值时再加 `--save-raw`。板子当时被其它程序占用，
> 单帧执行时间约 1.2 s，**不是干净的板端性能结果**。

## 1. 重要前提：输入是预先算好的

S7 是不固定外参模型，ORTM 不接收 `occ_img2ego`，而是接收：

```text
8 个基础输入
+ 7 对 coors_depth_* / coors_img_*
+ coors_bev
= 23 个输入
```

因此板端程序不负责图像预处理和 coors 计算；每帧的 23 个输入先在 3090 上生成。
这也是文件流/验证集部署最直接的方式：

```text
3090: 数据集 + SparseDrive export model
      -> board_frames/<model>/<frame>/  (23 个 .bin + inputs.txt)
板端: NFS 读取 frame 目录 -> ORTM -> 输出/可视化
```

实时流如果标定固定，coors 可以预计算并复用；标定变化时在主机重算 coors。

## 2. 交叉编译

在 3090 上：

```bash
cd /home/fjm/tong/sdk/main/component/media/npu/samples/app/sparse
bash 00_build.sh
```

生成 `sample_sparse`（aarch64）。依赖 `libcomponent_log.so` 和 OpenCV 已在本目录/官方
`samples/third_party` 中。

## 3. 生成验证帧（3090）

SparseDrive 根目录：

```bash
cd /home/fjm/tong/SparseDrive
source /home/fjm/miniconda3/etc/profile.d/conda.sh
conda activate sparsedrive

PYTHONPATH=. python tools/prepare_board_frames.py \
  --config projects/configs/ep3/d8.py \
  --checkpoint ckpt/d8.pth \
  --start 0 --limit 1 \
  --output board_frames/d8
```

保持紧密桶时，全量 val 可能有极少数帧超过桶容量。若希望跳过这些帧继续跑：

```bash
PYTHONPATH=. python tools/prepare_board_frames.py \
  --config projects/configs/ep3/d8.py --checkpoint ckpt/d8.pth \
  --output board_frames/d8 --skip-overflow --limit 0
```

跳过的帧会写入 `board_frames/d8_skipped.txt`，不会生成对应 frame 目录。
例如当前 val 的 frame 789 会触发一次 `269 rays` 的容量溢出。跳过策略适合快速跑完整 val；
如果要做严格全量指标，应记录被跳过的帧，或改用更大的高射线桶重新导出/编译。

输出：

```text
board_frames/d8/00000/
  img.bin, projection_mat.bin, history_*.bin, time_interval.bin, history_valid.bin
  coors_depth_*.bin, coors_img_*.bin, coors_bev.bin
  inputs.txt
  meta.json
board_frames/d8_manifest.txt
```

注意：

- 每帧 `img.bin` 约 13 MB；`--limit 0` 会生成全部验证集（约 6019 帧，约 90 GB），
  不要默认执行。
- `inputs.txt` 的文件顺序必须与 ORTM/ONNX 输入顺序一致；不要手工改名排序。
- 预生成时 history 由 3090 模型顺序产生；板端当前直接使用这些 history。
  如果要在板端做 history 回灌，可在推理后把 `next_history_*` 覆盖到下一帧输入。

## 4. 挂载 3090 到板端

板端：

```sh
mkdir -p /tmp/3090
mount -t nfs -o nolock,vers=3,tcp 10.10.10.16:/home/fjm/tong /tmp/3090
```

检查：

```sh
ls /tmp/3090/SparseDrive/board_frames/d8/00000
ls /tmp/3090/Compilation/app/sparse/results/d8/latest/
```

## 5. 运行单帧

板端：

```sh
cd /tmp/3090/sdk/main/component/media/npu/samples/app/sparse
export LD_LIBRARY_PATH=".:$(pwd)/../../third_party/opencv/lib/aarch64:$(pwd)/../../libs:/tmp/3090/sdk/main/component/system/smr/out:/opt/lib"

./sample_sparse \
  --model /tmp/3090/Compilation/app/sparse/results/d8/latest/d8.ortm \
  --frame /tmp/3090/SparseDrive/board_frames/d8/00000 \
  --out result/d8_frame0 \
  --cores 1 --repeat 1
```

输出写在 app/sparse/result 下（板端通过 NFS 写回 3090 的
/home/fjm/tong/sdk/main/component/media/npu/samples/app/sparse/result）：

```text
vis.jpg                默认唯一图像输出（按你给的模板）：
                       - 顶部标题 + 2x3 六相机原图；预测框按类别着色，GT 白色
                       - 底部三栏：Detection BEV（+-51.2m，深色、距离圈/网格、
                         红色 Ego 车）、OCC prediction / BEV、OCC GT / BEV
                       - OCC 使用 camera-visible mask，free=17 透明，其余 17 类
                         使用 Occ3D/模板配色；底部有类别图例
                       - GT 来自 meta.json 的 gt_boxes/gt_labels；OCC GT 来自
                         frame 目录的 occ_gt.bin / occ_mask.bin
run.txt                单帧 preprocess/inference/postprocess 耗时
```

默认**不保存** `det_logits.bin`、`det_boxes.bin`、`det_quality.bin`、
`occ_label.bin`、`next_history_*.bin` 等 raw 输出。调试时加 `--save-raw` 才会把
这些输出写到输出目录；加 `--no-vis` 可关闭 `vis.jpg` 生成（例如只测时间或跑全量验证）。

`vis.jpg` 的相机图来自 `meta.json` 的 `images` 字段和 `--data-root`（默认
`/tmp/3090/datasets/nuscenes`）；需要原始六路图像存在。命令行不再打印所有输入/输出描述，
每帧只输出：

```text
frame 0 preprocess=... ms inference=... ms postprocess=... ms total=... ms
```

## 6. 多帧 manifest

`tools/prepare_board_frames.py` 同时生成：

```text
board_frames/d8_manifest.txt
```

板端：

```sh
./sample_sparse \
  --model /tmp/3090/Compilation/app/sparse/results/d8/latest/d8.ortm \
  --manifest /tmp/3090/SparseDrive/board_frames/d8_manifest.txt \
  --out result/d8_frames \
  --cores 1 --repeat 1
```

每帧输出到 `frame_00000`、`frame_00001`……；默认只写 `vis.jpg`（如不需要可视化可加
`--no-vis`，只写总 `run.txt`），不再保存每帧 raw 输出。

## 7. 关于验证指标

当前板端程序已经完成 **推理 + 可视化**；raw 输出默认关闭。mAP/NDS/OCC mIoU 的板端统计还没有接入；
如果要做严格全量验证，建议下一步：

1. 用 `prepare_board_frames.py --limit 0` 生成全量帧（注意磁盘）；
2. 板端按 manifest 跑完，保存每帧 `det_*.bin` / `occ_label.bin`；
3. 在 3090 上用 GT 统一计算检测 mAP/NDS 和 OCC mIoU。

这样可以避免把复杂指标代码放进板端，也便于复用 3090 上已有的验证脚本。

## 8. 测速说明

`run.txt` 现在分别记录：

- `preprocess_ms`：读取 23 个输入 binary 并拷贝到 NPU 输入缓冲；
- `inference_ms`：`ot_avp_npu_execute` 的纯模型执行；
- `postprocess_ms`：读取六路原始图像和生成 `vis.jpg`（默认不 dump raw）。

测试时板子被占用/NFS 较慢，单帧约 preprocess 1.26 s、inference 1.20 s、postprocess 0.82 s；
`inference_ms` 才是模型执行时间。正式测速应在板子空闲、输入放本地缓存、关闭可视化时预热后重复测量。

## 9. 清理

测试结束可卸载：

```sh
umount /tmp/3090
```
