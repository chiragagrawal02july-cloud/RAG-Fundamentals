import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from google import genai

from config import (
    BASE_DIR,
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    TOP_K
)

from src.embeddings import (
    load_embedding_model,
    generate_embeddings
)

from src.vector_store import (
    create_vector_store,
    save_vector_store
)

from src.retriever import retrieve_documents
from src.generation import generate_answer
from src.evaluation import evaluate_retrieval


# --------------------------------
# 1. Load datasets
# --------------------------------

def load_datasets():

    corpus_path = BASE_DIR / "data/processed/corpus.csv"
    evaluation_path = BASE_DIR / "evaluation/evaluation_questions.csv"

    documents = pd.read_csv(corpus_path)
    evaluation_df = pd.read_csv(evaluation_path)

    print(f"Total documents: {len(documents)}")
    print(f"Total evaluation questions: {len(evaluation_df)}")

    return documents, evaluation_df


# --------------------------------
# 2. Initialize Gemini
# --------------------------------

def initialize_gemini():

    if not GEMINI_API_KEY:
        raise ValueError("Gemini API key not found in .env file")

    client = genai.Client(api_key=GEMINI_API_KEY)

    print("Gemini client initialized successfully")

    return client


# --------------------------------
# 3. Build RAG pipeline
# --------------------------------

def build_rag_pipeline(documents):

    print("\nLoading embedding model...")

    model = load_embedding_model(EMBEDDING_MODEL)

    print("\nGenerating document embeddings...")

    embeddings = generate_embeddings(
        model,
        documents["text"].fillna("").tolist()
    )

    print("\nCreating FAISS vector store...")

    index = create_vector_store(embeddings)

    save_vector_store(
        index,
        str(BASE_DIR / "results/faiss_index.bin")
    )

    return model, index


# --------------------------------
# 4. Ask a question
# --------------------------------

def ask_question(query, model, index, documents, client):

    retrieved_documents = retrieve_documents(
        query,
        model,
        index,
        documents,
        top_k=TOP_K
    )

    answer = generate_answer(
        query,
        retrieved_documents,
        client,
        GENERATION_MODEL
    )

    return answer, retrieved_documents


# --------------------------------
# 5. Evaluate RAG retrieval
# --------------------------------

def run_evaluation(evaluation_df, model, index, documents):

    results_df = evaluate_retrieval(
        evaluation_df,
        model,
        index,
        documents,
        top_k=TOP_K
    )

    output_path = BASE_DIR / "results/retrieval_evaluation.csv"

    results_df.to_csv(output_path, index=False)

    print("\nEvaluation Results:")
    print(results_df.describe())

    print(f"\nResults saved to: {output_path}")


# --------------------------------
# 6. Main function
# --------------------------------

def main():

    print("Starting RAG Fundamentals Pipeline")

    documents, evaluation_df = load_datasets()

    client = initialize_gemini()

    model, index = build_rag_pipeline(documents)

    run_evaluation(
        evaluation_df,
        model,
        index,
        documents
    )

    print("\nRAG Pipeline is ready!")

    while True:

        query = input("\nEnter your question (type 'exit' to stop): ")

        if query.lower() == "exit":
            print("Exiting RAG Pipeline")
            break

        answer, retrieved_documents = ask_question(
            query,
            model,
            index,
            documents,
            client
        )

        print("\nAnswer:")
        print(answer)

        print("\nRetrieved Documents:")

        for document in retrieved_documents:

            print(
                f"- {document['title']} "
                f"(Score: {document['similarity_score']:.4f})"
            )


if __name__ == "__main__":
    main()