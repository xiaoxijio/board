#!/usr/bin/env python3
"""One-time PKL -> JSONL metadata export only. Images and Occ3D NPZ remain untouched.

This is not a PC inference/evaluation/visualization program. All application work
is performed by sample_det_occ on the board.
"""
import argparse
import json
import pickle
from pathlib import Path
import time
import math


def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, 'tolist'):
        return plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def relative(value):
    return str(value).split('nuscenes/', 1)[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/home/fjm/tong/datasets/nuscenes')
    parser.add_argument('--infos')
    parser.add_argument('--output', default='dataset_index.jsonl')
    parser.add_argument('--limit', type=int, default=0, help='Export first N records; 0=all. Never converts image pixels.')
    parser.add_argument('--det-gt', action='store_true', help='Also export official filtered detection GT; loads nuScenes metadata, no model execution')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('limit must be nonnegative')
    start = time.monotonic()
    root = Path(args.data_root)
    with open(args.infos or root / 'bevdetv3-nuscenes_infos_val.pkl', 'rb') as stream:
        content = pickle.load(stream)
    infos = sorted(content['infos'], key=lambda x: x['timestamp'])
    total = len(infos)
    if args.limit:
        infos = infos[:args.limit]
    gt = nusc = None
    if args.det_gt:
        from nuscenes import NuScenes
        from nuscenes.eval.common.loaders import load_gt, add_center_dist, filter_eval_boxes
        from nuscenes.eval.detection.data_classes import DetectionBox
        from nuscenes.eval.detection.config import config_factory
        version = content['metadata']['version']
        split = 'mini_val' if version == 'v1.0-mini' else 'val'
        nusc = NuScenes(version=version, dataroot=str(root), verbose=False)
        gt = filter_eval_boxes(nusc, add_center_dist(nusc, load_gt(nusc, split, DetectionBox, verbose=False)),
                               config_factory('detection_cvpr_2019').class_range, verbose=False)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    fields = ('data_path', 'sensor2ego_translation', 'sensor2ego_rotation',
              'ego2global_translation', 'ego2global_rotation', 'cam_intrinsic')
    with temporary.open('w') as stream:
        header = dict(format='det_occ_index_v1', dataset_samples=total, exported_samples=len(infos),
                      version=content['metadata']['version'], detection_gt=args.det_gt,
                      note='Metadata only. Original JPEG/PNG and labels.npz are read by board C++.')
        stream.write(json.dumps(header) + '\n')
        for info in infos:
            cams = {name: {k: plain(cam[k]) for k in fields} for name, cam in info['cams'].items()}
            for cam in cams.values():
                cam['data_path'] = relative(cam['data_path'])
            frame = dict(token=info['token'], scene=Path(info['occ_path']).parent.name,
                         gt=relative(info['occ_path']) + '/labels.npz', cams=cams,
                         timestamp=int(info['timestamp']))
            if gt is not None:
                frame['det_gt'] = [plain(box.serialize()) for box in gt[info['token']]]
                sample = nusc.get('sample', info['token'])
                lidar = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
                frame['eval_ego_translation'] = nusc.get('ego_pose', lidar['ego_pose_token'])['translation']
                racks = []
                for token in sample['anns']:
                    ann = nusc.get('sample_annotation', token)
                    if ann['category_name'] == 'static_object.bicycle_rack':
                        racks.append({k: ann[k] for k in ('translation', 'rotation', 'size')})
                frame['bike_racks'] = racks
            stream.write(json.dumps(frame, separators=(',', ':'), allow_nan=False) + '\n')
    temporary.replace(output)
    print(f'Exported {len(infos)}/{total} metadata records, {output.stat().st_size/1024**2:.2f} MiB, {time.monotonic()-start:.2f} s: {output}')
    print('No image conversion, no GT voxel conversion, no model inference, no metric computation.')


if __name__ == '__main__':
    main()
