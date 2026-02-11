import requests
import os
from .embedding import get_embeddings
from .vector_store import VectorStore
from .ingest import extract_text, chunk_text
from .config import HUGGINGFACE_API_KEY, HF_MODEL

# ✅ Updated Hugging Face Router URL
HF_API_URL = f"https://router.huggingface.co/hf-inference/models/{HF_MODEL}"

headers = {
    "Authorization": f"Bearer {HUGGINGFACE_API_KEY}",
    "Content-Type": "application/json"
}

vector_store = None


# ===============================
# RAG SETUP
# ===============================

def setup_rag():
    global vector_store

    print("Building vector index from PDF...")

    text = extract_text()
    chunks = chunk_text(text)

    embeddings = get_embeddings(chunks)

    vector_store = VectorStore(len(embeddings[0]))
    vector_store.add(embeddings, chunks)
    vector_store.save()

    print("Vector index created and saved.")


def load_rag():
    global vector_store

    print("Loading existing vector index...")
    vector_store = VectorStore(384)
    vector_store.load()
    print("Vector index loaded.")


# ===============================
# HUGGING FACE CALL (SAFE VERSION)
# ===============================

def call_huggingface_llm(prompt):

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 300,
            "temperature": 0.3
        }
    }

    try:
        response = requests.post(
            HF_API_URL,
            headers=headers,
            json=payload,
            timeout=60
        )

        print("HF Status Code:", response.status_code)

        # ❌ If not successful response
        if response.status_code != 200:
            return f"HuggingFace Error {response.status_code}: {response.text}"

        # Try parsing JSON safely
        try:
            result = response.json()
        except Exception:
            return f"HF returned non-JSON response: {response.text}"

        # Normal generation case
        if isinstance(result, list):
            return result[0].get("generated_text", "No generated text found.")

        # Sometimes HF returns dict with error
        if isinstance(result, dict) and "error" in result:
            return f"HuggingFace Error: {result['error']}"

        return str(result)

    except requests.exceptions.RequestException as e:
        return f"Request failed: {str(e)}"


# ===============================
# MAIN RAG ANSWER FUNCTION
# ===============================

def answer_question(question):

    if vector_store is None:
        return "Vector store not initialized."

    # Step 1: Embed user query
    query_embedding = get_embeddings([question])

    # Step 2: Retrieve top chunks
    context_chunks = vector_store.search(query_embedding)

    context = "\n".join(context_chunks)

    # Step 3: Build grounded prompt
    prompt = f"""
You are AgroBot, an agricultural expert.

Use ONLY the provided tomato knowledge to answer.

Context:
{context}

Question:
{question}

Answer clearly for farmers.
"""

    # Step 4: Call LLM
    return call_huggingface_llm(prompt)
