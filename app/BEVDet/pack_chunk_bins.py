#!/usr/bin/env python3
"""将旧原始几何 bin（ranks_depth/ranks_feat/ends/rank_starts f32）转换为
分块体素池化紧凑 bin（BDBIN002），供板端 v2 模型使用。

格式（小端）：
  header 32 B: magic[8]="BDBIN002"
               uint32 n_chunks, len_rd_comp, len_cv_comp, reserved[3]
  payload: zlib(int32 ranks_depth[:n_chunks*G] bytes)
           zlib(int32 chunk_voxel[:n_chunks] bytes)
其中 G=16，DEPTH_ZERO=249216（图内追加的零 depth 行索引），
FEAT_ZERO=4224（由 ranks_depth 公式自然得到），补位 chunk 的 voxel=16384。
"""
import argparse, json, multiprocessing as mp, os, os.path as osp, struct, sys, time, zlib
import numpy as np

N_CAP = 184320
V_CAP = 13312
BEV_N = 128 * 128
G = 16
N_ALL = 6 * 59 * 16 * 44        # 249216
DEPTH_ZERO = N_ALL
C_CAP = 16496
HEADER = struct.Struct('<8s6I')
MAGIC = b'BDBIN002'


def raw_to_chunks(raw_path):
    raw = np.fromfile(raw_path, dtype=np.float32)
    if raw.size != 2 * N_CAP + 2 * V_CAP:
        raise RuntimeError('bad raw size %s: %d' % (raw_path, raw.size))
    rd = raw[:N_CAP].astype(np.int64)
    ends = raw[2 * N_CAP:2 * N_CAP + V_CAP].astype(np.int64)
    rs = raw[2 * N_CAP + V_CAP:].astype(np.int64)
    n_vox = int(np.sum(rs < BEV_N))
    crd, cv = [], []
    prev = -1
    for i in range(n_vox):
        e = int(ends[i])
        if e <= prev:
            continue
        s = prev + 1
        prev = e
        seg = rd[s:e + 1]
        v = int(rs[i])
        for k in range(0, len(seg), G):
            chunk = seg[k:k + G]
            b = np.full((G,), DEPTH_ZERO, dtype=np.int32)
            b[:len(chunk)] = chunk
            crd.append(b)
            cv.append(v)
    n_chunks = len(cv)
    if n_chunks > C_CAP:
        raise RuntimeError('n_chunks %d > C_CAP %d (%s)' % (n_chunks, C_CAP, raw_path))
    rd_out = np.concatenate(crd).astype(np.int32) if crd else np.zeros((0,), np.int32)
    cv_out = np.array(cv, dtype=np.int32)
    return rd_out, cv_out, n_chunks, n_vox


def pack_one(args):
    tok, src_dir, dst_dir = args
    src = osp.join(src_dir, tok + '.bin')
    dst = osp.join(dst_dir, tok + '.bin')
    rd, cv, nc, nv = raw_to_chunks(src)
    c_rd = zlib.compress(rd.tobytes(), 6)
    # chunk_voxel 近似递增，存一阶差分
    dcv = np.diff(cv, prepend=0).astype(np.int32) if len(cv) else np.zeros((0,), np.int32)
    c_cv = zlib.compress(dcv.tobytes(), 6)
    tmp = dst + '.tmp.%d' % os.getpid()
    with open(tmp, 'wb') as f:
        f.write(HEADER.pack(MAGIC, nc, len(c_rd), len(c_cv), 0, 0, 0))
        f.write(c_rd)
        f.write(c_cv)
    os.replace(tmp, dst)
    return osp.getsize(dst), nc, nv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src-dir', default='/home/fjm/tong/datasets/bevdet_r1_bins_raw')
    ap.add_argument('--dst-dir', default='/home/fjm/tong/datasets/bevdet_r1_chunk_bins')
    ap.add_argument('--tokens', nargs='*', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.dst_dir, exist_ok=True)
    if args.tokens:
        tokens = args.tokens
    else:
        tokens = sorted(f[:-4] for f in os.listdir(args.src_dir) if f.endswith('.bin'))
        if args.limit:
            tokens = tokens[:args.limit]
    tasks = [(t, args.src_dir, args.dst_dir) for t in tokens]
    t0 = time.time(); total = 0; cmax = 0
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i, (sz, nc, nv) in enumerate(pool.imap_unordered(pack_one, tasks, chunksize=8), 1):
            total += sz; cmax = max(cmax, nc)
            if i % 200 == 0 or i == len(tasks):
                print('[%d/%d] %.1fs avg=%.0f max_chunks=%d' % (
                    i, len(tasks), time.time() - t0, total / i, cmax), flush=True)
    print('packed %d chunk bins, total %.2f GiB, max_chunks=%d' % (
        len(tasks), total / 1024 ** 3, cmax))


if __name__ == '__main__':
    main()
