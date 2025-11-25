from datasets import load_dataset
from pathlib import Path

# Load dataset
dataset = load_dataset("Ecoaetix/uFRED-NoSplit")

# Get unique sequence IDs
sequence_ids = set()
for row in dataset['train']:
    sequence_ids.add(row['sequence_id'])

# Sort for readability
sequence_ids = sorted(sequence_ids)

# Write to file
output_file = Path(__file__).parent / "sequence_ids.txt"
with open(output_file, 'w') as f:
    f.write(f"Total unique sequence IDs: {len(sequence_ids)}\n")
    for seq_id in sequence_ids:
        f.write(f"{seq_id}\n")
