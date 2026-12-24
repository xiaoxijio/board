#!/usr/bin/env python3
"""在 3090 上为 BEVDet r1 全量 val 预计算几何索引 bin（一次性耗时步骤）。

每个 token 生成一个 `<token>.bin`，内容为按 r1.json `geometry_inputs` 顺序拼接的
float32 数组（ORTM 运行时输入格式）：
    ranks_depth  [184320]
    ranks_feat   [184320]
    ends         [13312]
    rank_starts  [13312]
补位规则与 ep1_tools/export_onnx.py::geometry_indices 完全一致：
ranks_depth/ranks_feat 补 0，ends 补最后一个有效 end，rank_starts 补 16384。
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
from pyquaternion import Quaternion

# 路径默认按 3090 环境设置
REPO = '/home/fjm/tong/BEVDet'
sys.path.insert(0, REPO)

from mmcv import Config
from mmdet3d.models import build_model

N_CAP = 184320
V_CAP = 13312
N_ALL = 6 * 59 * 16 * 44
DUMMY_RANK = 128 * 128


def make_geom(manifest_line, cfg, device):
    cams = manifest_line['cams']
    cam_cfg = cfg.data.val.dataset.pipeline[0].data_config if hasattr(cfg.data.val, 'dataset') else None
    # r1.py: data_config 顶层定义；通过 val pipeline PrepareImageInputs 取
    for t in cfg.data.val.pipeline:
        if t['type'] == 'PrepareImageInputs':
            cam_cfg = t['data_config']
            break
    cam_names = cam_cfg['cams']
    H, W = cam_cfg['src_size']

    s2e_list, e2g_list, intr_list, pr_list, pt_list = [], [], [], [], []
    for name in cam_names:
        cam = cams[name]
        w, x, y, z = cam['sensor2ego_rotation']
        R = torch.tensor(Quaternion(w, x, y, z).rotation_matrix, dtype=torch.float32)
        s2e = torch.eye(4)
        s2e[:3, :3] = R
        s2e[:3, 3] = torch.tensor(cam['sensor2ego_translation'], dtype=torch.float32)
        w, x, y, z = cam['ego2global_rotation']
        Rg = torch.tensor(Quaternion(w, x, y, z).rotation_matrix, dtype=torch.float32)
        e2g = torch.eye(4)
        e2g[:3, :3] = Rg
        e2g[:3, 3] = torch.tensor(cam['ego2global_translation'], dtype=torch.float32)
        s2e_list.append(s2e)
        e2g_list.append(e2g)
        intr = torch.tensor(cam['cam_intrinsic'], dtype=torch.float32)
        intr_list.append(intr)

        # PrepareImageInputs sample_augmentation + img_transform (is_train=False)
        fH, fW = cam_cfg['input_size']
        resize = float(fW) / float(W) + cam_cfg.get('resize_test', 0.0)
        resize_dims = (int(W * resize), int(H * resize))
        newW, newH = resize_dims
        crop_h = int((1 - np.mean(cam_cfg['crop_h'])) * newH) - fH
        crop_w = int(max(0, newW - fW) / 2)
        crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
        post_rot = torch.eye(3)
        post_tran = torch.zeros(3)
        post_rot2 = torch.eye(2) * resize
        post_tran2 = torch.zeros(2) - torch.tensor(crop[:2], dtype=torch.float32)
        post_tran[:2] = post_tran2
        post_rot[:2, :2] = post_rot2
        pr_list.append(post_rot)
        pt_list.append(post_tran)

    s2e = torch.stack(s2e_list).view(1, 6, 4, 4).to(device)
    e2g = torch.stack(e2g_list).view(1, 6, 4, 4).to(device)
    intr = torch.stack(intr_list).view(1, 6, 3, 3).to(device)
    pr = torch.stack(pr_list).view(1, 6, 3, 3).to(device)
    pt = torch.stack(pt_list).view(1, 6, 3).to(device)
    bda = torch.eye(4).view(1, 4, 4).to(device)
    return s2e, e2g, intr, pr, pt, bda


def process_records(records, cfg_or_path, vt_or_outdir, device=None, output_dir=None,
                    skip_existing=False, total=0):
    """Worker: process a list of manifest records. Supports single-process and fork-pool calls."""
    if isinstance(cfg_or_path, str):
        # pool worker: build model/config locally (CPU, exact export ordering)
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        cfg = Config.fromfile(cfg_or_path)
        cfg.model.pretrained = None
        model = build_model(cfg.model, test_cfg=cfg.get('test_cfg')).eval()
        vt = model.img_view_transformer
        dev = torch.device('cpu')
        outdir = vt_or_outdir
    else:
        cfg = cfg_or_path
        vt = vt_or_outdir
        dev = device
        outdir = output_dir
    res = dict(frames=0, n_kept_min=10**9, n_kept_max=0, n_vox_min=10**9, n_vox_max=0)
    for rec in records:
        tok = rec['token']
        out_path = osp.join(outdir, tok + '.bin')
        if skip_existing and osp.isfile(out_path) and osp.getsize(out_path) == 4 * (2 * N_CAP + 2 * V_CAP):
            res['frames'] += 1
            continue
        s2e, e2g, intr, pr, pt, bda = make_geom(rec, cfg, dev)
        keyego2global = e2g[:, 0, ...].unsqueeze(1)
        global2keyego = torch.inverse(keyego2global.double())
        s2key = (global2keyego @ e2g.double() @ s2e.double()).float()
        coor = vt.get_lidar_coor(s2key, e2g, intr, pr, pt, bda)
        rb, rd, rf, ist, ilen = vt.voxel_pooling_prepare_v2(coor)
        if rb is None:
            raise RuntimeError('no valid points: ' + tok)
        n_kept = int(rd.numel())
        n_vox = int(ist.numel())
        if n_kept > N_CAP or n_vox > V_CAP:
            raise RuntimeError('capacity exceeded token=%s n_kept=%d n_vox=%d' % (tok, n_kept, n_vox))
        ends_v = (ist.long() + ilen.long() - 1).cpu().numpy().astype(np.int32)
        starts_v = rb[ist.long()].cpu().numpy().astype(np.int32)
        ranks_depth = np.zeros((N_CAP,), dtype=np.int32)
        ranks_depth[:n_kept] = rd.cpu().numpy().astype(np.int32)
        ranks_feat = np.zeros((N_CAP,), dtype=np.int32)
        ranks_feat[:n_kept] = rf.cpu().numpy().astype(np.int32)
        ends = np.full((V_CAP,), ends_v[-1], dtype=np.int32)
        ends[:n_vox] = ends_v
        rank_starts = np.full((V_CAP,), DUMMY_RANK, dtype=np.int32)
        rank_starts[:n_vox] = starts_v
        tmp = out_path + '.tmp.%d' % os.getpid()
        with open(tmp, 'wb') as f:
            for arr in (ranks_depth, ranks_feat, ends, rank_starts):
                arr.astype(np.float32).tofile(f)
        os.replace(tmp, out_path)
        res['frames'] += 1
        res['n_kept_min'] = min(res['n_kept_min'], n_kept)
        res['n_kept_max'] = max(res['n_kept_max'], n_kept)
        res['n_vox_min'] = min(res['n_vox_min'], n_vox)
        res['n_vox_max'] = max(res['n_vox_max'], n_vox)
        if total and res['frames'] % 100 == 0:
            print('worker %d: %d processed' % (os.getpid(), res['frames']), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', default='/home/fjm/tong/sdk/main/component/media/npu/samples/app/BEVDet/dataset_index.jsonl')
    ap.add_argument('--output-dir', default='/home/fjm/tong/datasets/bevdet_r1_bins_raw')
    ap.add_argument('--config', default='/home/fjm/tong/BEVDet/configs/ep1/r1.py')
    ap.add_argument('--limit', type=int, default=0, help='only first N manifest records; 0=all')
    ap.add_argument('--tokens', nargs='*', default=None, help='only generate these tokens')
    ap.add_argument('--skip-existing', action='store_true')
    ap.add_argument('--stats', default='bins_stats.json')
    ap.add_argument('--device', default='cpu', help='cpu matches export_onnx geometry_indices exactly')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg')).eval()
    device = torch.device(args.device)
    vt = model.img_view_transformer.to(device)
    for m in model.modules():
        if hasattr(m, 'grid_lower_bound'):
            m.grid_lower_bound = m.grid_lower_bound.to(device)
            m.grid_interval = m.grid_interval.to(device)
    os.makedirs(args.output_dir, exist_ok=True)

    lines = open(args.manifest).read().splitlines()
    header = json.loads(lines[0])
    records = [json.loads(x) for x in lines[1:]]
    if args.tokens:
        wanted = set(args.tokens)
        records = [r for r in records if r['token'] in wanted]
    if args.limit:
        records = records[:args.limit]

    t_all = time.time()
    stats = dict(frames=0, n_kept_min=10**9, n_kept_max=0, n_vox_min=10**9, n_vox_max=0,
                 header=header['format'])
    if args.workers <= 1:
        part = process_records(records, cfg, vt, device, args.output_dir, args.skip_existing,
                               len(records))
    else:
        import multiprocessing as mp
        chunks = [records[i::args.workers] for i in range(args.workers)]
        chunks = [c for c in chunks if c]
        with mp.get_context('fork').Pool(len(chunks)) as pool:
            parts = pool.starmap(process_records, [
                (c, args.config, args.output_dir, args.skip_existing, 0) for c in chunks])
        part = {}
        for x in parts:
            for k, v in x.items():
                if k == 'frames':
                    part['frames'] = part.get('frames', 0) + v
                elif k != 'header':
                    part[k] = min(part.get(k, v), v) if k.endswith('_min') else max(part.get(k, v), v)
    stats.update(part)
    with open(osp.join(args.output_dir, args.stats), 'w') as f:
        json.dump(stats, f, indent=2)
    el = time.time() - t_all
    print('done %d frames in %.1fs (%.1f ms/frame)' % (stats['frames'], el, 1000 * el / max(1, stats['frames'])))
    print(stats)


if __name__ == '__main__':
    main()
