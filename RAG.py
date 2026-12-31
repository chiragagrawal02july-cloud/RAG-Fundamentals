import streamlit as st
import pandas as pd
from main import (
    load_datasets, initialize_gemini,
    build_rag_pipeline, ask_question, run_evaluation
)

st.set_page_config(
    page_title="RAG Fundamentals",
    page_icon="🤖",
    layout="wide"
)

@st.cache_resource(show_spinner=False)
def load_rag_resources():
    documents, evaluation_df = load_datasets()
    client = initialize_gemini()
    model, index = build_rag_pipeline(documents)
    return documents, evaluation_df, client, model, index

st.title("🤖 RAG Fundamentals")
st.caption("Retrieval-Augmented Generation using FAISS, Sentence Transformers and Gemini")
st.divider()

try:
    with st.spinner("Loading RAG pipeline... Please wait."):
        documents, evaluation_df, client, model, index = (load_rag_resources())

    st.success("RAG Pipeline is ready!")

except Exception as e:
    st.error(f"Error initializing RAG pipeline: {e}")
    st.stop()


with st.sidebar:
    st.header("⚙️ RAG Information")
    st.metric("Total Documents", len(documents))
    st.metric("Evaluation Questions", len(evaluation_df))
    st.metric("Embedding Dimension", index.d)
    st.metric("Indexed Documents", index.ntotal)
    st.divider
    st.subheader("Pipeline")
    st.write("1. Document Loading")
    st.write("2. Embedding Generation")
    st.write("3. FAISS Vector Search")
    st.write("4. Document Retrieval")
    st.write("5. Gemini Answer Generation")
    st.divider()

    st.subheader("Retrieval Evaluation")

    if st.button("Run Evaluation", use_container_width=True):
        try:
            with st.spinner("Evaluating retrieval performance..."):
                run_evaluation(
                    evaluation_df, model, index,
                    documents
                )

                results_df = pd.read_csv("results/retrieval_evaluation.csv")
            
            st.success("Evaluation Completed!")

            st.metric(
                "Mean Recall", f"{results_df['recall'].mean():.2%}"
            )

            st.metric(
                "Mean Reciprocal Rank", f"{results_df['reciprocal_rank'].mean():.2%}"
            )

        except Exception as e:
            st.error(f"Evaluation Failed: {e}")


if "message" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📚 Retrieved Sources"):
                for i, document in enumerate(
                    message["sources"], start=1
                ):
                    st.markdown(f"**{i}. {document['title']}**")

                    st.write(
                        f"Similarity Score: "
                        f"{document['similarity_score']:.4f}"
                    )

                    st.write(document.get("text", "")[:500])

                    st.divider()


# --------------------------------
# 7. User Question
# --------------------------------

query = st.chat_input("Ask a question about Machine Learning, NLP or Deep Learning...")


if query:

    # Display user question

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):

        st.markdown(query)


    # Generate answer

    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching documents and generating answer..."):

                answer, retrieved_documents = ask_question(
                    query,
                    model,
                    index,
                    documents,
                    client
                )

            st.markdown(answer)

            # Show retrieved documents

            with st.expander("📚 Retrieved Sources"):

                for i, document in enumerate(
                    retrieved_documents,
                    start=1
                ):

                    st.markdown(
                        f"**{i}. {document['title']}**"
                    )

                    st.write(
                        f"Similarity Score: "
                        f"{document['similarity_score']:.4f}"
                    )

                    st.write(
                        document.get("text", "")[:500]
                    )

                    st.divider()


            # Save assistant response

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": retrieved_documents
            })

        except Exception as e:

            st.error(f"Error generating answer: {e}")


# --------------------------------
# 8. Footer
# --------------------------------

st.divider()

st.caption(
    "RAG Fundamentals Project | Python | FAISS | Sentence Transformers | Google Gemini"
)
