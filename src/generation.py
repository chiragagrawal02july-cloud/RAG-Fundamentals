# --------------------------------
# 1. Generate answer using Gemini
# --------------------------------

def generate_answer(
    query,
    retrieved_documents,
    client,
    model_name="gemini-2.5-flash"
):
    """
    Generate an answer using Gemini based on retrieved documents.
    """

    # Prepare context from retrieved documents
    context = ""

    for i, document in enumerate(retrieved_documents, start=1):

        context += f"""
Document {i}
Title: {document.get('title', 'Unknown')}
Content: {document.get('text', '')}

"""

    # Create prompt
    prompt = f"""
You are a helpful AI assistant.

Answer the user's question using only the provided context.

If the answer is not available in the context,
clearly say that you don't know.

Context:
{context}

Question:
{query}

Answer:
"""

    # Generate response using Gemini
    response = client.models.generate_content(
        model=model_name,
        contents=prompt
    )

    return response.text