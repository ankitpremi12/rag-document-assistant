import os
import json
import numpy as np
import faiss
from tqdm import tqdm

EMBED_MODEL = "all-MiniLM-L6-v2"

def fetch_segments(segment_folder):
    manifest_path = os.path.join(segment_folder, "segment_meta.json")
    with open(manifest_path, "r") as f:
        meta_data = json.load(f)

    text_segments = []
    for entry in meta_data:
        with open(entry["filepath"], "r", encoding="utf-8") as text_file:
            text_segments.append(text_file.read())
    return text_segments, meta_data

def construct_vector_index(segment_folder, db_folder):
    print(f"Importing text segments from {segment_folder}...")
    texts, meta = fetch_segments(segment_folder)
    print(f"Successfully loaded {len(texts)} texts.")

    print(f"Initializing embedding transformer: {EMBED_MODEL}")
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as err:
        raise ModuleNotFoundError(
            "Missing 'sentence-transformers' library. Please install it."
        ) from err
        
    transformer = SentenceTransformer(EMBED_MODEL)

    print("Computing vectors...")
    vector_list = []
    chunk_size = 32
    
    for idx in tqdm(range(0, len(texts), chunk_size)):
        text_batch = texts[idx : idx + chunk_size]
        batch_vectors = transformer.encode(text_batch, normalize_embeddings=True)
        vector_list.extend(batch_vectors)

    vector_matrix = np.array(vector_list, dtype=np.float32)
    print(f"Final vector dimensions: {vector_matrix.shape}")

    vector_dim = vector_matrix.shape[1]
    faiss_index = faiss.IndexFlatIP(vector_dim)
    faiss_index.add(vector_matrix)
    print(f"FAISS index successfully populated with {faiss_index.ntotal} items.")

    os.makedirs(db_folder, exist_ok=True)
    faiss.write_index(faiss_index, os.path.join(db_folder, "faiss_index.bin"))

    store_data = {"texts": texts, "meta": meta}
    with open(os.path.join(db_folder, "text_store.json"), "w") as out_f:
        json.dump(store_data, out_f, indent=2)

    db_settings = {
        "transformer_name": EMBED_MODEL,
        "dimensions": vector_dim,
        "total_items": len(texts),
        "search_algo": "IndexFlatIP"
    }
    with open(os.path.join(db_folder, "db_settings.json"), "w") as out_f:
        json.dump(db_settings, out_f, indent=2)

    print(f"Database successfully saved to {db_folder}")
    return faiss_index, texts, meta

def restore_vector_index(db_folder):
    mandatory_files = ["faiss_index.bin", "text_store.json", "db_settings.json"]
    missing = [file for file in mandatory_files if not os.path.exists(os.path.join(db_folder, file))]
    
    if missing:
        raise FileNotFoundError(f"Database is corrupt. Missing components: {', '.join(missing)}")

    faiss_index = faiss.read_index(os.path.join(db_folder, "faiss_index.bin"))

    with open(os.path.join(db_folder, "text_store.json"), "r") as f:
        stored_data = json.load(f)

    with open(os.path.join(db_folder, "db_settings.json"), "r") as f:
        settings = json.load(f)

    return faiss_index, stored_data["texts"], stored_data["meta"], settings
