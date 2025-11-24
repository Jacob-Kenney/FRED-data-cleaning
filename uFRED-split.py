import os
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from datasets import Features, Value, Image, Sequence, Dataset, DatasetDict
from huggingface_hub import login

# Configuration
DATASET_NAME = "Ecoaetix/uFRED" 
DATA_DIR = Path.home() / "data" / "FRED" / "FRED"
DATASET_FEATURES = Features({
    'sequence_id': Value('int32'),
    'frame_id': Value('int32'),
    'timestamp': Value('string'),
    'rgb_image': Image(),
    'event_image': Image(),
    'bounding_box': Sequence(Value('float32')),  # nullable: [x1, y1, x2, y2] or None
    'track_id': Value('int32'),  # nullable
    'class': Value('string'),  # nullable
})

# File paths for test and train splits
TEST_DIRS = list((DATA_DIR / "test").glob("*.zip"))
TRAIN_DIRS = list((DATA_DIR / "train").glob("*.zip"))
ALL_DIRS = TEST_DIRS + TRAIN_DIRS

def upload_dataset(hf_token: str | None = None):
    if hf_token is not None:
        login(token=hf_token)
    
    train_dataset = Dataset.from_generator(lambda: zip_generator(TRAIN_DIRS), features=DATASET_FEATURES)
    test_dataset = Dataset.from_generator(lambda: zip_generator(TEST_DIRS), features=DATASET_FEATURES)
    
    dataset = DatasetDict({
        'train': train_dataset,
        'test': test_dataset
    })
    dataset.push_to_hub(DATASET_NAME)

def zip_generator(dirs):
    for path in dirs:
        sequence_id = int(path.stem)

        with zipfile.ZipFile(path, 'r') as zf:
            # Get image paths and timestamps
            rgb_frames = {}
            event_frames = {}
            annotations = []

            # Search files and load images
            for file in zf.namelist():
                basename = os.path.basename(file)

                # Get all RGB frames
                if '/RGB/' in file and file.endswith('.jpg'):
                    timestamp = parse_rgb_timestamp(file)
                    rgb_frames[basename] = (timestamp, file)

                # Get all event frames
                elif '/Event/Frames/' in file and file.endswith('.png'):
                    timestamp = parse_event_timestamp(file)
                    event_frames[basename] = (timestamp, file)

                # Get coordinates
                elif file.endswith('coordinates.txt'):
                    with zf.open(file) as f:
                        coordinates_text = [line for line in f.read().decode('utf-8').splitlines() if line.strip()]
                        annotations = parse_coordinates(coordinates_text)
                        del coordinates_text

            # Sort files by timestamps
            sorted_rgb_files = sorted(rgb_frames.items(), key=lambda x: x[1][0])
            if not sorted_rgb_files:
                print(f"Warning: No RGB frames found in {path.name}")
                continue
            del rgb_frames
            sorted_event_files = sorted(event_frames.items(), key=lambda x: x[1][0])
            if not sorted_event_files:
                print(f"Warning: No event frames found in {path.name}")
                continue
            del event_frames

            # Pair RGB and event frames by index 
            num_frames = min(len(sorted_rgb_files), len(sorted_event_files))

            # Build event timestamp to frame index mapping
            event_ts_to_index = {}
            for idx in range(num_frames):
                basename, (event_ts, full_path) = sorted_event_files[idx]
                event_ts_to_index[event_ts] = idx

            # Map annotations to their closest event frame index
            annotation_map = defaultdict(list)
            for ann in annotations:
                # Convert annotation time to microseconds
                ann_us = int(ann['time'] * 1e6)

                # Find closest event frame timestamp
                if event_ts_to_index:
                    closest_event_ts = min(event_ts_to_index.keys(), key=lambda x: abs(x - ann_us))
                    frame_idx = event_ts_to_index[closest_event_ts]
                    annotation_map[frame_idx].append(ann)

            # Process each paired frame
            for frame_id in range(num_frames):
                # Get RGB frame
                rgb_basename, (rgb_timestamp, rgb_full_path) = sorted_rgb_files[frame_id]
                rgb_image = zf.read(rgb_full_path)

                # Get event frame
                event_basename, (event_timestamp, event_full_path) = sorted_event_files[frame_id]
                event_image = zf.read(event_full_path)

                # Format timestamp string from event timestamp
                timestamp_seconds = event_timestamp / 1e6

                # Get annotations for this frame
                frame_annotations = annotation_map.get(frame_id, [])

                if frame_annotations:
                    # Create one row per object in this frame
                    for ann in frame_annotations:
                        yield {
                            'sequence_id': sequence_id,
                            'frame_id': frame_id,
                            'timestamp': str(timestamp_seconds),
                            'rgb_image': rgb_image,
                            'event_image': event_image,
                            'bounding_box': [ann['x1'], ann['y1'], ann['x2'], ann['y2']],
                            'track_id': ann['track_id'],
                            'class': ann['class']
                        }
                else:
                    # Create a single row with no objects
                    yield {
                        'sequence_id': sequence_id,
                        'frame_id': frame_id,
                        'timestamp': str(timestamp_seconds),
                        'rgb_image': rgb_image,
                        'event_image': event_image,
                        'bounding_box': [],
                        'track_id': -1,
                        'class': ''
                    }
                    

def parse_rgb_timestamp(filename):
    match = re.search(r'Video_\d+_(\d+)_(\d+)_([\d.]+)\.jpg', filename)
    if match:
        hours, minutes, seconds = match.groups()
        total_seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        return total_seconds
    return 0.0

def parse_event_timestamp(filename):
    match = re.search(r'Video_\d+_frame_(\d+)\.png', filename)
    if match:
        return int(match.group(1))
    return 0

def parse_coordinates(coordinates_text):
    annotations = []
        
    for line in coordinates_text:
        # Get time
        if ':' not in line:
            print(f"Warning: No ':' separator found in line: {line}")
            continue

        time_part, rest = line.split(':', 1)
        parts = [p.strip() for p in rest.split(',')]

        if len(parts) >= 6:
            try:
                annotation = {
                    'time': float(time_part.strip()),
                    'x1': float(parts[0]),
                    'y1': float(parts[1]),
                    'x2': float(parts[2]),
                    'y2': float(parts[3]),
                    'track_id': int(parts[4]),
                    'class': parts[5]
                }
                annotations.append(annotation)
            except (ValueError, IndexError) as e:
                print(f"Warning: Could not parse annotation line: {line} - {e}")
                continue

    return annotations

if __name__ == "__main__":
    upload_dataset(hf_token=os.getenv("HF_TOKEN"))