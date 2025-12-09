import os
import pickle
import sys

import numpy as np
from tqdm import tqdm

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes_geoext.nugeo import NuScenesGeoExt
except ImportError as e:
    print(f"Error: Required libraries not found. Please run 'pip install nuscenes-devkit nuscenes-geoext'")
    print(f"Original error: {e}")
    sys.exit(1)

NUSCENES_ROOT = 'data/nuscenes'

GEOEXT_DATAROOT = 'data/nuScenes-Geography'


PKL_FILE_PATHS = [
    'data/infos/vad_nuscenes_infos_temporal_train.pkl',
    'data/infos/vad_nuscenes_infos_temporal_val.pkl'
]

NUSCENES_VERSION = 'v1.0-trainval'

def main():
    if not os.path.exists(NUSCENES_ROOT):
        print(f"Error: nuScenes root not found at '{NUSCENES_ROOT}'")
        return
    if not os.path.exists(GEOEXT_DATAROOT):
        print(f"Error: GeoExt dataroot not found at '{GEOEXT_DATAROOT}'")
        return

    missing_files = []
    for pkl_path in PKL_FILE_PATHS:
        if not os.path.exists(pkl_path):
            missing_files.append(pkl_path)

    if missing_files:
        print(f"Error: Following PKL files not found:")
        for file in missing_files:
            print(f"  - {file}")
        return

    print(f"Loading nuScenes dataset (version: {NUSCENES_VERSION})...")
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=NUSCENES_ROOT, verbose=True)
    nugeo = NuScenesGeoExt(dataroot=NUSCENES_ROOT, version=NUSCENES_VERSION, geoext_dataroot=GEOEXT_DATAROOT)
    print("SDKs loaded successfully.")

    total_processed_samples = 0
    total_failed_streetview = 0

    for pkl_path in PKL_FILE_PATHS:
        print(f"\n{'='*60}")
        print(f"Processing file: {pkl_path}")
        print(f"{'='*60}")

        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        if 'infos' not in data:
            print(f"Error: The .pkl file does not contain an 'infos' key. Please check the file format.")
            continue

        infos = data['infos']
        print(f"Found {len(infos)} samples to process in this file.")

        camera_types = [
            'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
            'CAM_BACK', 'CAM_BACK_RIGHT', 'CAM_BACK_LEFT'
        ]

        failed_count = 0
        for info in tqdm(infos, desc=f"Augmenting {os.path.basename(pkl_path)}"):
            sample_token = info['token']
            sample = nusc.get('sample', sample_token)
            lidar_token = sample['data']['LIDAR_TOP']
            sd_rec = nusc.get('sample_data', lidar_token)

            info['streetview'] = {}
            for cam in camera_types:
                cam_token = sample['data'][cam]
                streetview_path = os.path.join(
                    GEOEXT_DATAROOT,
                    'streetview/cams',
                    sample['token'],
                    f'{cam_token}.jpg'
                )
                if os.path.exists(streetview_path):
                    streetview_entry = {
                        'data_path': streetview_path,
                        'token': cam_token,
                        'available': True
                    }
                    try:
                        K = nugeo.get("streetview_intrinsic", cam_token)
                        E = nugeo.get("streetview_extrinsic", cam_token)
                        streetview_entry['K'] = np.asarray(K, dtype=np.float32)
                        streetview_entry['extrinsic'] = np.asarray(E, dtype=np.float32)
                        if hasattr(nugeo, 'streetview_size'):
                            w, h = nugeo.streetview_size
                            streetview_entry['size'] = (int(w), int(h))
                    except Exception as e:
                        pass
                    info['streetview'][cam] = streetview_entry
                else:
                    failed_count += 1
                    info['streetview'][cam] = {'available': False, 'token': cam_token}

            ego_pose_token = sd_rec['ego_pose_token']
            satellite_path = os.path.join(
                GEOEXT_DATAROOT,
                'sat_slice',
                f"{sample['token']}.png"
            )
            if os.path.exists(satellite_path):
                sat_entry = {
                    'data_path': satellite_path,
                    'token': ego_pose_token,
                    'available': True,
                    'size': (400, 400)
                }
                try:
                    W, H = sat_entry['size']
                    s = 0.15  # meter per pixel
                    cx, cy = W / 2.0, H / 2.0
                    M = np.array([[s,   0.0, -s * cx],
                            [0.0, -s,  s * cy],
                            [0.0, 0.0, 1.0]], dtype=np.float32)
                    sat_entry['pix2ego'] = M
                except Exception:
                    pass
                info['satellite'] = sat_entry
            else:
                info['satellite'] = {'available': False, 'token': ego_pose_token}

        data['infos'] = infos

        print(f"\nSaving augmented data back to: {pkl_path}")
        print(f"Missing streetview images in this file: {failed_count}")

        import shutil
        shutil.copy(pkl_path, pkl_path + '.bak')
        print("Original file backed up to " + pkl_path + '.bak')

        with open(pkl_path, 'wb') as f:
            pickle.dump(data, f)

        print(f"File {os.path.basename(pkl_path)} processed successfully!")

        total_processed_samples += len(infos)
        total_failed_streetview += failed_count

    print(f"\n{'='*60}")
    print("ALL FILES PROCESSED!")
    print(f"{'='*60}")
    print(f"Total files processed: {len(PKL_FILE_PATHS)}")
    print(f"Total samples processed: {total_processed_samples}")
    print(f"Total missing streetview images: {total_failed_streetview}")
    print("Process completed successfully!")


if __name__ == '__main__':
    main()