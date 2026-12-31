from sentence_transformers import SentenceTransformer


# --------------------------------
# 1. Load embedding model
# --------------------------------

def load_embedding_model(model_name="all-MiniLM-L6-v2"):

    model = SentenceTransformer(model_name)

    print(f"Embedding model loaded: {model_name}")
    print(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")

    return model


# --------------------------------
# 2. Generate document embeddings
# --------------------------------

def generate_embeddings(
    model,
    texts,
    normalize_embeddings=True
):

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=True
    )

    return embeddings


# --------------------------------
# 3. Generate query embedding
# --------------------------------

def generate_query_embedding(
    model,
    query,
    normalize_embeddings=True
):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings
    )

    return query_embedding