
import requests
import pandas as pd
import re
from bs4 import BeautifulSoup
from pathlib import Path


# --------------------------------
# 1. Extract text from a webpage
# --------------------------------

def extract_document(url, category):

    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30
        )

        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unnecessary HTML elements
        for tag in soup([
            "script", "style", "nav",
            "footer", "header", "aside"
        ]):
            tag.decompose()

        content = soup.find("main") or soup.find("article")

        if content is None:
            return None

        title = soup.title.get_text(strip=True) if soup.title else "Untitled"

        text = content.get_text(separator=" ", strip=True)

        # Clean extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Ignore very short documents
        if len(text) < 2000:
            return None

        return {
            "category": category,
            "title": title,
            "text": text,
            "source_url": url,
            "char_count": len(text)
        }

    except Exception as e:
        print(f"Error processing {url}: {e}")
        return None


# --------------------------------
# 2. Collect all document URLs
# --------------------------------

URL_GROUPS = {

    "ML": [
        "https://scikit-learn.org/stable/modules/preprocessing.html",
        "https://scikit-learn.org/stable/modules/linear_model.html",
        "https://scikit-learn.org/stable/modules/tree.html",
        "https://scikit-learn.org/stable/modules/ensemble.html",
        "https://scikit-learn.org/stable/modules/clustering.html",
        "https://scikit-learn.org/stable/modules/svm.html",
        "https://scikit-learn.org/stable/modules/neighbors.html",
        "https://scikit-learn.org/stable/modules/naive_bayes.html",
        "https://scikit-learn.org/stable/modules/model_evaluation.html",
        "https://scikit-learn.org/stable/modules/feature_selection.html",
        "https://scikit-learn.org/stable/modules/lda_qda.html",
        "https://scikit-learn.org/stable/modules/kernel_ridge.html",
        "https://scikit-learn.org/stable/modules/sgd.html",
        "https://scikit-learn.org/stable/modules/gaussian_process.html",
        "https://scikit-learn.org/stable/modules/cross_decomposition.html",
        "https://scikit-learn.org/stable/modules/multiclass.html",
        "https://scikit-learn.org/stable/modules/semi_supervised.html",
        "https://scikit-learn.org/stable/modules/mixture.html",
        "https://scikit-learn.org/stable/modules/manifold.html",
        "https://scikit-learn.org/stable/modules/decomposition.html"
    ],

    "DL": [
        "https://pytorch.org/tutorials/beginner/basics/intro.html",
        "https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html",
        "https://pytorch.org/tutorials/beginner/basics/data_tutorial.html",
        "https://pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html",
        "https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html",
        "https://pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html",
        "https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html",
        "https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html",
        "https://pytorch.org/tutorials/beginner/introyt/trainingyt.html",
        "https://pytorch.org/tutorials/beginner/introyt/modelsyt.html",
        "https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html",
        "https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html",
        "https://pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html",
        "https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html",
        "https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html",
        "https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html"
    ],

    "NLP": [
        "https://huggingface.co/learn/nlp-course/chapter1/1",
        "https://huggingface.co/learn/nlp-course/chapter1/2",
        "https://huggingface.co/learn/nlp-course/chapter2/1",
        "https://huggingface.co/learn/nlp-course/chapter2/2",
        "https://huggingface.co/learn/nlp-course/chapter3/1",
        "https://huggingface.co/learn/nlp-course/chapter2/3",
        "https://huggingface.co/learn/nlp-course/chapter2/4",
        "https://huggingface.co/learn/nlp-course/chapter3/2",
        "https://huggingface.co/learn/nlp-course/chapter3/3",
        "https://huggingface.co/learn/nlp-course/chapter4/1",
        "https://huggingface.co/learn/nlp-course/chapter4/2",
        "https://huggingface.co/learn/nlp-course/chapter4/3",
        "https://huggingface.co/learn/nlp-course/chapter5/1",
        "https://huggingface.co/learn/nlp-course/chapter5/2",
        "https://huggingface.co/learn/nlp-course/chapter6/1",
        "https://huggingface.co/learn/nlp-course/chapter7/1"
    ]
}


# --------------------------------
# 3. Collect documents
# --------------------------------

def collect_documents():

    documents = []

    for category, urls in URL_GROUPS.items():

        print(f"\nCollecting {category} documents...")

        for url in urls:

            print(f"Processing: {url}")

            document = extract_document(url, category)

            if document is not None:
                documents.append(document)

    # Remove duplicate documents using source URL
    unique_documents = {
        doc["source_url"]: doc
        for doc in documents
    }

    return list(unique_documents.values())


# --------------------------------
# 4. Save corpus as CSV
# --------------------------------

def save_corpus(documents, output_path="data/processed/corpus.csv"):

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(documents)

    df.to_csv(output_file, index=False)

    print(f"\nCorpus saved successfully: {output_file}")
    print(f"Total documents: {len(df)}")

    return df
