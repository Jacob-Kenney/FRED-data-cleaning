#!/usr/bin/env python3
"""
Upload FRED dataset to Hugging Face Hub with no split.
The dataset contains zip files in the FRED directory.
"""

import os
import re
import zipfile
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
import io

from datasets import Dataset, Features, Value, Image
from PIL import Image as PILImage
from tqdm import tqdm

# Configuration
DATASET_NAME = "JK-Ying-Long/uFRED"
DATA_DIR = Path.home() / "data" / "FRED" / "FRED"


def parse_rgb_timestamp(filename: str) -> float:
    """
    Parse RGB filename to extract timestamp in seconds.
    Format: Video_<sequenceID>_<HH>_<MM>_<SS.SSSSSS>.jpg
    Returns: timestamp in seconds from start (HH:MM:SS.microseconds)
    """
    match = re.search(r'Video_\d+_(\d+)_(\d+)_([\d.]+)\.jpg', filename)
    if match:
        hours, minutes, seconds = match.groups()
        total_seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        return total_seconds
    return 0.0


def parse_event_timestamp(filename: str) -> int:
    """
    Parse event frame filename to extract timestamp in microseconds.
    Format: Video_<sequenceID>_frame_<eventFrameIndex>.png
    Returns: timestamp in microseconds
    """
    match = re.search(r'Video_\d+_frame_(\d+)\.png', filename)
    if match:
        return int(match.group(1))
    return 0


def format_timestamp(seconds: float) -> str:
    """
    Format timestamp as HH:MM:SS.SSSSSS string.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:09.6f}"


def find_closest_frame(timestamp: float, frames: Dict[str, float]) -> Optional[str]:
    """
    Find the frame filename with timestamp closest to the given timestamp.

    Args:
        timestamp: Target timestamp in seconds
        frames: Dict mapping filename to timestamp

    Returns:
        Filename of closest frame, or None if no frames
    """
    if not frames:
        return None

    closest_file = min(frames.items(), key=lambda x: abs(x[1] - timestamp))
    return closest_file[0]


def parse_annotations(coordinates_text: str) -> List[Dict]:
    """
    Parse coordinates.txt content.
    Format: <time>, <x1>, <y1>, <x2>, <y2>, <id>, <class>

    Returns:
        List of annotation dictionaries
    """
    annotations = []
    for line in coordinates_text.strip().split('\n'):
        if not line.strip():
            continue

        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 7:
            try:
                ann = {
                    'time': float(parts[0]),
                    'x1': float(parts[1]),
                    'y1': float(parts[2]),
                    'x2': float(parts[3]),
                    'y2': float(parts[4]),
                    'track_id': int(parts[5]),
                    'class': parts[6]
                }
                annotations.append(ann)
            except (ValueError, IndexError) as e:
                print(f"Warning: Could not parse annotation line: {line} - {e}")
                continue

    return annotations


'''
Dataset Source Formt:

Each sequence is contained in <sequenceID>.zip, e.g. 0.zip, 1.zip, ..., 230.zip.

Each extracted zip contains:
- /Event
- /Event/Frames
- /Event/Frames/Video_<sequenceID>_frame_<eventFrameIndex>.png
- /RGB/Video_<sequenceID>_<HH>_<MM>_<SS.SSSSSS>.jpg
- coordinates.txt

Definitions:

eventFrameIndex: Integer timestamp in microseconds from the start of the sequence corresponding to the end of the event aggregation window.
RGB timestamps: encoded as HH:MM:SS.microseconds in the filename
coordinates.txt: contains annotated bounding boxes.


Annotation Format (coordinates.txt):

Each line: <time>, <x1>, <y1>, <x2>, <y2>, <id>, <class>

Where:
time = annotation timestamp in seconds.microseconds from the start of the sequence
x1, y1 = top-left corner of the bounding box
x2, y2 = bottom-right corner of the bounding box
id = unique identifier for the drone, consistent across frames (for tracking)
class = drone type label (string)

Task: Create a hugging face dataset with one row per object instance per frame -- including frames with no objects

For every annotation line (coordinates.txt):
- Convert the annotation timestamp (seconds.microseconds) to a corresponding RGB frame and event frame

RGB frame selection:
- Match the annotation timestamp to the RGB image whose timestamp in the filename (HH_MM_SS.microseconds) is closest in absolute time

Event frame selection:
- Convert annotation timestamp to microseconds: ann_us = time * 1e6
- Select the frame whose <eventFrameIndex> is closest to ann_us

Frame ordering:
- For each sequenceID, frames must be sorted by annotation time ascending
- Assign consecutive frame_id values for each sequenceID, starting from 0, in timestamp order
- Multiple objects in the same frame share the same sequenceID and frame_id BUT have a different row with different track_id

Dataset Row Structure:

Each row must contain:

- sequenceID (int)
- frame_id (int) # consecutive per sequence, sorted by annotation time
- timestamp (string) # string to preserve the original timestamp, formatted as HH:MM:SS.SSSSSS from the RGB filename
- RGB_image (datasets.Image()) # RGB image
- event_image (datasets.Image()) # Event image
- bounding_box (tuple of 4 floats) # (x1, y1, x2, y2)
- track_id (int) # unique identifier for the drone, consistent across frames (for tracking)
- class (string) # drone type label

Important:
- If a frame has multiple drones, produce one row per drone instance. Each row with identical sequenceID, frame_id, timestamp, RGB_image, event_image, but the different bounding_box, track_id, and class.
- All rows sshould be uploadable using huggingface 'dataset.Dataset' with Image() features.
- The dataset must include all rows from training and test sets with no split in the uploaded dataset
'''


def process_sequence_zip(zip_path: Path, sequence_id: int) -> List[Dict]:
    """
    Process a single sequence zip file and return dataset rows.

    Args:
        zip_path: Path to the zip file
        sequence_id: Sequence ID (extracted from filename)

    Returns:
        List of dataset row dictionaries
    """
    rows = []

    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            # Load all RGB frames
            rgb_frames = {}  # filename -> timestamp
            rgb_images = {}  # filename -> PIL Image

            # Load all event frames
            event_frames = {}  # filename -> timestamp (microseconds)
            event_images = {}  # filename -> PIL Image

            # Load coordinates
            coordinates_text = None

            # First pass: catalog all files
            for file_info in zf.filelist:
                filename = file_info.filename

                if '/RGB/' in filename and filename.endswith('.jpg'):
                    timestamp = parse_rgb_timestamp(filename)
                    basename = os.path.basename(filename)
                    rgb_frames[basename] = timestamp

                    # Load image
                    with zf.open(file_info) as f:
                        img = PILImage.open(io.BytesIO(f.read()))
                        rgb_images[basename] = img.copy()

                elif '/Event/Frames/' in filename and filename.endswith('.png'):
                    timestamp_us = parse_event_timestamp(filename)
                    basename = os.path.basename(filename)
                    event_frames[basename] = timestamp_us

                    # Load image
                    with zf.open(file_info) as f:
                        img = PILImage.open(io.BytesIO(f.read()))
                        event_images[basename] = img.copy()

                elif filename.endswith('coordinates.txt'):
                    with zf.open(file_info) as f:
                        coordinates_text = f.read().decode('utf-8')

            # Parse annotations
            if coordinates_text is None:
                print(f"Warning: No coordinates.txt found in {zip_path.name}")
                return rows

            annotations = parse_annotations(coordinates_text)

            if not annotations:
                print(f"Warning: No valid annotations in {zip_path.name}")
                return rows

            # Sort annotations by timestamp
            annotations.sort(key=lambda x: x['time'])

            # Group annotations by timestamp (same frame)
            frame_groups = defaultdict(list)
            for ann in annotations:
                frame_groups[ann['time']].append(ann)

            # Process each unique timestamp (frame)
            sorted_timestamps = sorted(frame_groups.keys())

            for frame_id, timestamp in enumerate(sorted_timestamps):
                # Find closest RGB frame
                rgb_file = find_closest_frame(timestamp, rgb_frames)
                rgb_image = rgb_images.get(rgb_file) if rgb_file else None

                # Find closest event frame
                timestamp_us = timestamp * 1e6
                event_file = find_closest_frame(timestamp_us, event_frames)
                event_image = event_images.get(event_file) if event_file else None

                # Format timestamp string
                timestamp_str = format_timestamp(timestamp)

                # Create one row per object in this frame
                for ann in frame_groups[timestamp]:
                    row = {
                        'sequence_id': sequence_id,
                        'frame_id': frame_id,
                        'timestamp': timestamp_str,
                        'rgb_image': rgb_image,
                        'event_image': event_image,
                        'bounding_box': [ann['x1'], ann['y1'], ann['x2'], ann['y2']],
                        'track_id': ann['track_id'],
                        'class': ann['class']
                    }
                    rows.append(row)

    except Exception as e:
        print(f"Error processing {zip_path.name}: {e}")
        import traceback
        traceback.print_exc()

    return rows


def process_all_sequences(data_dir: Path) -> Optional[Dataset]:
    """
    Process all zip files in the data directory (no split).

    Args:
        data_dir: Path to directory containing zip files

    Returns:
        Dataset object or None
    """
    if not data_dir.exists():
        print(f"Warning: Directory {data_dir} does not exist")
        return None

    zip_files = sorted(data_dir.glob("*.zip"))

    if not zip_files:
        print(f"Warning: No zip files found in {data_dir}")
        return None

    print(f"\nProcessing all sequences: {len(zip_files)} zip files")

    all_rows = []

    for zip_path in tqdm(zip_files, desc="Processing sequences"):
        # Extract sequence ID from filename (e.g., "0.zip" -> 0)
        try:
            sequence_id = int(zip_path.stem)
        except ValueError:
            print(f"Warning: Could not extract sequence ID from {zip_path.name}")
            continue

        rows = process_sequence_zip(zip_path, sequence_id)
        all_rows.extend(rows)

    print(f"Total rows: {len(all_rows)}")

    if not all_rows:
        return None

    # Create dataset
    dataset = Dataset.from_list(all_rows)

    return dataset


def main():
    """Main function to process and upload FRED dataset."""

    print("=" * 80)
    print("FRED Dataset Processing for Hugging Face (No Split)")
    print("=" * 80)
    print(f"\nDataset name: {DATASET_NAME}")
    print(f"Data directory: {DATA_DIR}")

    # Check if data directory exists
    if not DATA_DIR.exists():
        print(f"\nError: Data directory {DATA_DIR} does not exist!")
        print("Please update DATA_DIR in the script.")
        return

    # Process all sequences
    print("\n" + "=" * 80)
    print("Processing All Sequences")
    print("=" * 80)
    dataset = process_all_sequences(DATA_DIR)

    if dataset is None:
        print("\nError: No data processed!")
        return

    # Print summary
    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    print(dataset)
    print(f"\nSample row:")
    print(dataset[0])

    # Upload to Hugging Face
    print("\n" + "=" * 80)
    print("Uploading to Hugging Face Hub")
    print("=" * 80)
    print(f"Target: {DATASET_NAME}")
    print("\nMake sure you have logged in with: huggingface-cli login")

    try:
        dataset.push_to_hub(
            DATASET_NAME,
            private=False,
        )
        print(f"\n✓ Successfully uploaded to: https://huggingface.co/datasets/{DATASET_NAME}")
    except Exception as e:
        print(f"\n✗ Error uploading: {e}")
        print("Make sure you're logged in: huggingface-cli login")


if __name__ == "__main__":
    main()