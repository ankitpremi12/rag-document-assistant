import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocess import process_and_segment
from src.embedder import construct_vector_index

INPUT_DIR = "data"
SEGMENTS_DIR = "chunks"
DB_DIR = "vectordb"

def run_setup():
    if not os.path.isdir(INPUT_DIR):
        print(f"Missing input folder: {INPUT_DIR}")
        sys.exit(1)

    available_files = [fname for fname in os.listdir(INPUT_DIR) if fname.lower().endswith((".pdf", ".txt"))]
    if not available_files:
        print("No valid documents found in /data. Please provide a PDF or TXT.")
        sys.exit(1)

    target_document = os.path.join(INPUT_DIR, available_files[0])
    print(f"Initializing extraction for: {target_document}")

    extracted_segments, segment_meta = process_and_segment(target_document, SEGMENTS_DIR)
    print(f"\nText segmentation complete. Total segments: {len(extracted_segments)}.\n")

    construct_vector_index(SEGMENTS_DIR, DB_DIR)
    print("\nSystem initialization finished! Execute `streamlit run app.py` to launch.")

if __name__ == "__main__":
    run_setup()
