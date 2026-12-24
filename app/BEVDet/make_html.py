#!/usr/bin/env python3
"""将板端 BEVDet r1（chunk pooling + 量化 occ_logits）结果生成自包含 HTML 回放页。

页面模板与 /home/fjm/tong/BEVDet/ep1_tools/visualize_ckpt.py 完全一致：
六路相机投影 3D 框（实线=预测，白色虚线=GT）、BEV 检测（±51.2m）、
占用预测/GT 俯视图（±25.6m）、帧播放与阈值滑条；所有图像/框/占用图内嵌在单个 HTML。

输入为板端 `--mode html` 输出目录（含 detections.jsonl、timings.csv、occ_pred/*.bin），
配合 dataset_index.jsonl 与原图/GT labels.npz 生成 HTML。建议在 3090 的 bevdet 环境运行：
  /home/fjm/miniconda3/envs/bevdet/bin/python make_html.py \
      --results results_board/r1_html --out results_board/r1_visualize.html
"""
import argparse, base64, csv, json, math, os, os.path as osp, sys
from collections import OrderedDict
import numpy as np
from PIL import Image
from pyquaternion import Quaternion

REPO_TOOLS = '/home/fjm/tong/BEVDet/ep1_tools'
if REPO_TOOLS not in sys.path:
    sys.path.insert(0, REPO_TOOLS)
import visualize_ckpt as vc

CORNER_BITS = np.array([[0,0,0],[0,0,1],[0,1,1],[0,1,0],
                        [1,0,0],[1,0,1],[1,1,1],[1,1,0]], dtype=np.float64)

def corners_from_box(x, y, z_center, l, w, h, yaw):
    # 与 mmdet3d LiDARInstance3DBoxes.corners / 板端 visualization corners 一致:
    # 底部 z = z_center - h/2，corners z = 底部 + [0, h]
    z0 = z_center - 0.5 * h
    c = CORNER_BITS.copy()
    c[:, 0] = (c[:, 0] - 0.5) * l
    c[:, 1] = (c[:, 1] - 0.5) * w
    c[:, 2] = z0 + c[:, 2] * h
    co, si = math.cos(yaw), math.sin(yaw)
    rx = co * c[:, 0] - si * c[:, 1]
    ry = si * c[:, 0] + co * c[:, 1]
    return np.stack([rx + x, ry + y, c[:, 2]], axis=1)

def rot_from_quat(q):
    w, x, y, z = q
    n = math.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])

def yaw_from_quat(q):
    w, x, y, z = q
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

def gt_boxes_ego(rec):
    """将 dataset_index 中全局 det_gt 转回 reference camera(CAM_FRONT) ego 坐标系。"""
    ref = rec['cams']['CAM_FRONT']
    R = rot_from_quat(ref['ego2global_rotation'])
    t = np.array(ref['ego2global_translation'], dtype=np.float64)
    labels = {n: i for i, n in enumerate(vc.DET_CLASSES)}
    out = []
    for g in rec.get('det_gt', []):
        name = g.get('detection_name')
        if name not in labels:
            continue
        cg = np.array(g['translation'], dtype=np.float64)
        ce = R.T @ (cg - t)
        yawg = yaw_from_quat(g['rotation'])
        hg = np.array([math.cos(yawg), math.sin(yawg), 0.0])
        he = R.T @ hg
        yawe = math.atan2(he[1], he[0])
        w_, l_, h_ = [float(v) for v in g['size']]  # nuScenes size = [w, l, h]
        c = corners_from_box(ce[0], ce[1], ce[2], l_, w_, h_, yawe)
        out.append(OrderedDict(c=[[round(float(v), 3) for v in p] for p in c],
                               k=int(labels[name])))
    return out

def get_gt_occ_npz(path):
    data = np.load(path)
    sem = data['semantics'].astype(np.uint8)
    mask = data['mask_camera'].astype(bool)
    h, w = sem.shape[:2]
    a = (h - 128) // 2
    sl = (slice(a, a + 128), slice(a, a + 128))
    return sem[sl], mask[sl]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', required=True, help='板端 --mode html 结果目录')
    ap.add_argument('--index', default='dataset_index.jsonl')
    ap.add_argument('--data-root', default='/home/fjm/tong/datasets/nuscenes')
    ap.add_argument('--out', required=True, help='输出 HTML 路径')
    ap.add_argument('--scenes', nargs='*', default=None)
    ap.add_argument('--max-frames-per-scene', type=int, default=0)
    ap.add_argument('--threshold', type=float, default=0.3)
    ap.add_argument('--image-width', type=int, default=640)
    ap.add_argument('--jpeg-quality', type=int, default=85)
    args = ap.parse_args()

    results_dir = args.results
    if not osp.isfile(osp.join(results_dir, 'detections.jsonl')):
        # 允许传入父目录，自动选择最新一次时间戳_PID 结果
        subs = sorted(osp.join(results_dir, d) for d in os.listdir(results_dir)
                      if osp.isfile(osp.join(results_dir, d, 'detections.jsonl')))
        if not subs:
            raise SystemExit('no detections.jsonl under ' + results_dir)
        results_dir = subs[-1]
        print('using results dir:', results_dir)
    dets = {}
    with open(osp.join(results_dir, 'detections.jsonl')) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                dets[r['token']] = r
    ms_map = {}
    tpath = osp.join(results_dir, 'timings.csv')
    if osp.isfile(tpath):
        with open(tpath) as f:
            for row in csv.DictReader(f):
                try:
                    ms_map[row['token']] = float(row.get('pipeline_ms', 0.0))
                except Exception:
                    pass
    records = []
    with open(args.index) as f:
        head = f.readline()
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r['token'] in dets:
                    records.append(r)
    scenes = OrderedDict()
    for r in records:
        scenes.setdefault(r['scene'], []).append(r)
    if args.scenes:
        chosen = args.scenes
    else:
        chosen = list(scenes.keys())
    vis_w = args.image_width
    vis_h = int(round(vis_w * 9.0 / 16.0))
    out_scenes = []
    total = 0
    for sc in chosen:
        if sc not in scenes:
            print('skip missing scene', sc)
            continue
        recs = scenes[sc]
        if args.max_frames_per_scene > 0:
            recs = recs[:args.max_frames_per_scene]
        frames = []
        for r in recs:
            tok = r['token']
            # 相机图像与标定
            imgs, cams = [], []
            for cam_name in vc.CAM_NAMES:
                cam = r['cams'][cam_name]
                pil = Image.open(osp.join(args.data_root, cam['data_path']))
                ow, oh = pil.size
                imgs.append(vc.b64_img(pil, vis_w, vis_h, args.jpeg_quality))
                R = rot_from_quat(cam['sensor2ego_rotation'])
                cams.append(dict(
                    R=[[round(float(v), 6) for v in row] for row in R],
                    t=[round(float(v), 5) for v in cam['sensor2ego_translation']],
                    K=[[round(float(v), 3) for v in row] for row in cam['cam_intrinsic']],
                    w=int(ow), h=int(oh)))
            # 预测框（ego 坐标系，板端 detections.jsonl 的 boxes 字段）
            preds = []
            for b in dets[tok]['boxes']:
                v = b['box']
                c = corners_from_box(v[0], v[1], v[2], v[3], v[4], v[5], v[6])
                preds.append(OrderedDict(
                    c=[[round(float(x), 3) for x in p] for p in c],
                    s=round(float(b['score']), 3), k=int(b['label'])))
            # GT 框（det_gt 全局 -> ego）
            gts = gt_boxes_ego(r)
            # 占用预测 / GT 俯视图
            pred_bin = osp.join(results_dir, 'occ_pred', tok + '.bin')
            occ_pred = np.fromfile(pred_bin, dtype=np.uint8)
            if occ_pred.size != 128 * 128 * 16:
                raise SystemExit('bad occ_pred size for ' + tok)
            occ_pred = occ_pred.reshape(128, 128, 16)
            sem_gt, mask_cam = get_gt_occ_npz(osp.join(args.data_root, r['gt']))
            frames.append(OrderedDict(
                token=tok, idx=int(r.get('index', total)),
                ms=round(ms_map.get(tok, 0.0), 2),
                imgs=imgs, cam=cams, preds=preds, gts=gts,
                occ_pred=vc.enc_map(vc.occ_topdown(occ_pred, mask_cam)),
                occ_gt=vc.enc_map(vc.occ_topdown(sem_gt, mask_cam))))
            total += 1
        out_scenes.append(OrderedDict(name=sc, frames=frames))
    if total == 0:
        raise SystemExit('no frames matched results/index')
    meta = OrderedDict(
        classes=vc.DET_CLASSES, classes_cn=vc.DET_CN, det_colors=vc.DET_COLORS,
        occ_classes=vc.OCC_CLASSES, occ_colors=vc.OCC_COLORS,
        cam_labels=vc.CAM_LABELS,
        range=51.2, grid=10.0, voxel=0.4,
        threshold=args.threshold, fps=10,
        build='r1-board-' + osp.basename(osp.normpath(results_dir)),
        checkpoint='LQ560ProV200 INT8 ORTM (chunk-pooling + U8 occ_logits + CPU argmax)',
        config='app/BEVDet/r1.json',
        frames_total=total)
    payload = OrderedDict(meta=meta, scenes=out_scenes)
    html = vc.html_template()
    html = html.replace('%%TITLE%%', 'BEVDet + FlashOCC 板端可视化回放')
    html = html.replace('%%BADGE%%', 'LQ560 · r1 板端')
    html = html.replace('%%SUBTITLE%%',
        'BEVDet 检测 + FlashOCC 占用 · LQ560 INT8 ORTM（chunk pooling）· 板端 C++ 推理')
    html = html.replace('%%THRESHOLD%%', '%.2f' % args.threshold)
    html = html.replace('%%THRESHOLD_TXT%%', '%.2f' % args.threshold)
    html = html.replace('%%EDGES%%', json.dumps(vc.BOX_EDGES))
    html = html.replace('%%BEV_IDX%%', json.dumps(vc.BEV_CORNER_IDX))
    html = html.replace('%%BEV_RANGE%%', '51.2')
    html = html.replace('%%DATA%%', json.dumps(payload, ensure_ascii=False, separators=(',', ':')))
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(html)
    print('wrote %s: %d frames, %.2f MiB' % (args.out, total, os.path.getsize(args.out) / 1024**2))

if __name__ == '__main__':
    main()
