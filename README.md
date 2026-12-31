# RAG Fundamentals

A hands-on implementation of **Retrieval-Augmented Generation (RAG)** using Python, Sentence Transformers, FAISS, and Google Gemini.

## Project Overview

This project explores how RAG systems work, how documents are processed and retrieved, and how retrieval quality affects LLM-generated answers.

The project covers document ingestion, text chunking, embeddings, vector search, retrieval evaluation, and answer generation.

## Features

- Document collection and preprocessing
- Fixed-size and overlapping text chunking
- Semantic embeddings using Sentence Transformers
- FAISS-based vector similarity search
- Top-K document retrieval
- Retrieval quality evaluation
- LLM-powered answer generation using Google Gemini
- Evaluation of retrieval quality, hallucinations, and token cost

## Technologies Used

- Python
- Pandas
- Sentence Transformers
- FAISS
- Google Gemini API
- Jupyter Notebook

## Project Structure

```text
RAG-Fundamentals/
│
├── data/
│   └── processed/
│       └── corpus.csv
│
├── evaluation/
│   └── evaluation_questions.csv
│
├── results/
│   └── evaluation result CSV files
│
├── src/
│   ├── data_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── evaluation.py
│   └── generation.py
│
├── config.py
├── main.py
├── RAG_Fundamentals.ipynb
├── .gitignore
└── README.md
```

## RAG Pipeline

1. Load documents from the corpus.
2. Split documents into chunks.
3. Generate vector embeddings.
4. Store embeddings in a FAISS index.
5. Retrieve relevant documents for a user query.
6. Pass retrieved context to Google Gemini.
7. Generate a context-based answer.
8. Evaluate retrieval performance.

## Evaluation

The project includes experiments covering:

- Chunking strategy comparison
- Retrieval quality and document matching
- Title prefix experiments
- Answer generation evaluation
- Hallucination analysis
- Retrieval quality versus token cost

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/chiragagrawal02july-cloud/RAG-Fundamentals.git
cd RAG-Fundamentals
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

Install the required packages:

```bash
pip install pandas numpy requests beautifulsoup4 sentence-transformers faiss-cpu google-genai python-dotenv
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```env
gemini_API_key=YOUR_GEMINI_API_KEY
```

Never upload your actual API key to GitHub.

### 5. Run the project

```bash
python main.py
```

## Author

**Chirag Agrawal**

GitHub: [chiragagrawal02july-cloud](https://github.com/chiragagrawal02july-cloud)