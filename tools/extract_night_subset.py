import os
import argparse
import pickle
import mmcv
from nuscenes.nuscenes import NuScenes
from typing import List, Dict, Any


def define_night_keywords() -> List[str]:
    return [
        'night',
        'dark',
        'sunset',
        'dusk',
        'evening',
        'twilight',
        'dawn',
        'low light',
        'lowlight',
        'nighttime'
    ]


def is_night_scene(scene_description: str, night_keywords: List[str]) -> bool:
    description_lower = scene_description.lower()
    return any(keyword in description_lower for keyword in night_keywords)


def load_pkl_file(pkl_path: str) -> Dict[str, Any]:
    print(f"Loading pkl file from: {pkl_path}")
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Pkl file not found: {pkl_path}")

    data = mmcv.load(pkl_path)
    print(f"Loaded {len(data['infos'])} samples from pkl file")
    return data


def extract_night_samples(
    val_data: Dict[str, Any],
    nusc: NuScenes,
    night_keywords: List[str]
) -> List[Dict[str, Any]]:
    val_infos = val_data['infos']
    night_samples = []

    print(f"Processing {len(val_infos)} samples to find night scenes...")

    scene_info_cache = {}

    for i, sample_info in enumerate(mmcv.track_iter_progress(val_infos)):
        scene_token = sample_info['scene_token']

        if scene_token not in scene_info_cache:
            scene_info = nusc.get('scene', scene_token)
            scene_info_cache[scene_token] = scene_info
        else:
            scene_info = scene_info_cache[scene_token]

        scene_description = scene_info['description']
        if is_night_scene(scene_description, night_keywords):
            night_samples.append(sample_info)

    print(f"Found {len(night_samples)} night scene samples out of {len(val_infos)} total samples")
    return night_samples


def save_night_subset(
    night_samples: List[Dict[str, Any]],
    original_metadata: Dict[str, Any],
    output_path: str
) -> None:
    print(f"Saving {len(night_samples)} night samples to: {output_path}")

    output_data = {
        'infos': night_samples,
        'metadata': original_metadata
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    mmcv.dump(output_data, output_path)
    print(f"Successfully saved night subset to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Extract night scene subset from val set pkl')
    parser.add_argument('--input_pkl', type=str, required=True,
                        help='Path to the original validation set pkl file')
    parser.add_argument('--output_pkl', type=str, required=True,
                        help='Path to save the night subset pkl file')
    parser.add_argument('--nusc_root', type=str, required=True,
                        help='Path to the nuScenes dataset root directory')
    parser.add_argument('--version', type=str, default='v1.0-trainval',
                        help='nuScenes dataset version (default: v1.0-trainval)')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed information about scene filtering')

    args = parser.parse_args()

    if not os.path.exists(args.input_pkl):
        raise FileNotFoundError(f"Input pkl file not found: {args.input_pkl}")

    if not os.path.exists(args.nusc_root):
        raise FileNotFoundError(f"nuScenes dataset root not found: {args.nusc_root}")

    night_keywords = define_night_keywords()
    print(f"Night keywords: {night_keywords}")

    print(f"Initializing NuScenes dataset with version: {args.version}")
    nusc = NuScenes(version=args.version, dataroot=args.nusc_root, verbose=False)

    val_data = load_pkl_file(args.input_pkl)

    night_samples = extract_night_samples(val_data, nusc, night_keywords)

    if args.verbose:
        print("\nDetailed scene filtering:")
        print("-" * 50)
        scene_counts = {}
        for sample in night_samples:
            scene_token = sample['scene_token']
            scene_info = nusc.get('scene', scene_token)
            scene_name = scene_info['name']
            scene_counts[scene_name] = scene_counts.get(scene_name, 0) + 1

        for scene_name, count in sorted(scene_counts.items()):
            scene_info = nusc.get('scene', [s for s in nusc.scene if s['name'] == scene_name][0]['token'])
            print(f"Scene: {scene_name} ({scene_info['description'][:50]}...) - {count} samples")
        print("-" * 50)

    save_night_subset(night_samples, val_data.get('metadata', {}), args.output_pkl)

    print(f"\nSummary:")
    print(f"Original validation set: {len(val_data['infos'])} samples")
    print(f"Night scene subset: {len(night_samples)} samples")
    print(f"Reduction ratio: {len(night_samples)/len(val_data['infos'])*100:.1f}%")
    print(f"Output saved to: {args.output_pkl}")


if __name__ == '__main__':
    main()