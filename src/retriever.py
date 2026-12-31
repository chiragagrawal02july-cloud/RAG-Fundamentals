import numpy as np
import faiss


# --------------------------------
# 1. Retrieve relevant documents
# --------------------------------

def retrieve_documents(query, model, index, documents, top_k=5):
    """
    Retrieve the most relevant documents for a query.
    """

    # Convert query into embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    # Normalize query embedding
    faiss.normalize_L2(query_embedding)

    # Search in FAISS index
    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        document = documents.iloc[int(idx)].to_dict()

        document["similarity_score"] = float(score)

        results.append(document)

    return results