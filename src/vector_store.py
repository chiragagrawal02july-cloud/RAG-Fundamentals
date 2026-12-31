import faiss
import numpy as np
from pathlib import Path


# --------------------------------
# 1. Create FAISS vector index
# --------------------------------

def create_vector_store(embeddings):
    """
    Create a FAISS index using document embeddings.
    """

    embeddings = np.asarray(embeddings, dtype="float32")

    # Normalize embeddings
    faiss.normalize_L2(embeddings)

    # Create index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Add embeddings
    index.add(embeddings)

    print(f"FAISS index created successfully!")
    print(f"Total vectors: {index.ntotal}")

    return index


# --------------------------------
# 2. Save FAISS index
# --------------------------------

def save_vector_store(index, file_path="results/faiss_index.bin"):
    """
    Save FAISS index to disk.
    """

    file_path = Path(file_path)

    file_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(file_path))

    print(f"Vector store saved: {file_path}")


# --------------------------------
# 3. Load FAISS index
# --------------------------------

def load_vector_store(file_path="results/faiss_index.bin"):
    """
    Load FAISS index from disk.
    """

    index = faiss.read_index(file_path)

    print(f"Vector store loaded: {file_path}")

    return index