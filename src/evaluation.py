import pandas as pd

from src.retriever import retrieve_documents


# --------------------------------
# 1. Calculate retrieval metrics
# --------------------------------

def calculate_retrieval_metrics(retrieved_documents, gold_document):

    retrieved_titles = [
        doc["title"] for doc in retrieved_documents
    ]

    reciprocal_rank = 0

    for rank, title in enumerate(retrieved_titles, start=1):

        if title == gold_document:
            reciprocal_rank = 1 / rank
            break

    recall = 1 if gold_document in retrieved_titles else 0

    return {
        "recall": recall,
        "reciprocal_rank": reciprocal_rank
    }


# --------------------------------
# 2. Evaluate retrieval system
# --------------------------------

def evaluate_retrieval(
    evaluation_df,
    model,
    index,
    documents,
    top_k=5
):

    results = []

    for _, row in evaluation_df.iterrows():

        # Skip unanswerable questions
        if not row["answerable"]:
            continue

        query = row["question"]
        gold_document = row["gold_document"]

        retrieved = retrieve_documents(
            query=query,
            model=model,
            index=index,
            documents=documents,
            top_k=top_k
        )

        metrics = calculate_retrieval_metrics(
            retrieved,
            gold_document
        )

        results.append({
            "question": query,
            "gold_document": gold_document,
            "recall": metrics["recall"],
            "reciprocal_rank": metrics["reciprocal_rank"]
        })

    results_df = pd.DataFrame(results)

    return results_df