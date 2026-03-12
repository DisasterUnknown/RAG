# RAG (Retrieval-Augmented Generation) — v1 vs v2 (Ollama + Chroma)

This project lets you ask questions about your own PDF files. It works by:

1. **Reading your PDFs**
2. **Splitting them into small chunks**
3. **Turning each chunk into an “embedding” (a number representation)**
4. **Storing those embeddings in a local database (Chroma)**
5. **When you ask a question, retrieving the most relevant chunks**
6. **Sending the chunks + your question to a local LLM (Ollama) to generate the answer**

If you’re new to programming: don’t worry—follow the steps in order and you’ll get a working result.

---

## What files are in this repo?

- **`populate_database.py`**: reads PDFs from `data_set2_qc/`, splits them, and saves them to a local vector database in `chroma/`.
- **`get_embedding_func.py`**: defines the embedding model used for search (`all-MiniLM-L6-v2`).
- **`query_data_v1.py`**: asks a question using RAG, then does **extra evaluation steps** (question-score + context-score) and may rewrite the answer.
- **`query_data_v2.py`**: asks a question using RAG, but tries to do **answer + scoring in a single JSON prompt**.
- **`test_rag_data_set1.py`**: basic tests that call v2, then ask the LLM to judge “true/false” about expected answers.

Generated (created after you run the scripts):

- **`chroma/`**: the local database folder (generated). This is ignored by git.

---

## Quick start (beginner-friendly)

### 1) Install everything

All install commands (Python packages + Ollama setup) are in:

- **`instructions.txt`**

### 2) Add your PDFs

Put your PDF files in this folder:

- `data_set2_qc/`

Example:

- `data_set2_qc/your_manual.pdf`

### 3) Build the database (ingest PDFs)

Run:

- `python populate_database.py --reset`

What this does:

- Deletes the old `chroma/` database (if it exists)
- Rebuilds it from PDFs in `data_set2_qc/`

### 4) Ask a question

Run either version:

- v1: `python query_data_v1.py "Your question here"`
- v2: `python query_data_v2.py "Your question here"`

---

## v1 vs v2 (step-by-step differences)

Both versions do the same first part:

1. Load your saved Chroma database from `chroma/`
2. Retrieve the top 5 most relevant text chunks for your question
3. Build a prompt containing the retrieved context + your question
4. Ask a local Ollama model (default: `mistral`)

After that, they are different:

### Version 1 (`query_data_v1.py`)

v1 is more “careful” and runs multiple model calls:

1. **Generate an answer** using context
2. **Score** whether the answer matches the question (0.0–1.0)
3. **Score** whether the answer is supported by the retrieved context (0.0–1.0)
4. Combine the scores into a **final credibility score**
5. If credibility is low, it makes a **corrected / safer response** (for example, asking for more context)

What you get on the console:

- The final response (or corrected response)
- The two scores + a combined score
- The source chunk IDs used

### Version 2 (`query_data_v2.py`)

v2 tries to do everything in **one prompt** and asks the model to respond as JSON:

- `"answer"`
- `"question_score"`
- `"context_score"`
- `"final_answer"`

Then the script attempts to parse that JSON. If parsing fails, it falls back to treating the output as plain text.

Key difference:

- **v1** does multiple smaller model calls (more steps, but simpler prompts per step)
- **v2** does a single bigger “do everything” call (fewer steps, but the model may not produce valid JSON every time)

---

## Switching the Ollama model (important)

This project uses Ollama via:

- `OllamaLLM(model="mistral")`

To change the model:

1. Pull the model:
   - `ollama pull llama3.1:8b` (example)
2. Update the model name in these files:
   - `query_data_v1.py`
   - `query_data_v2.py`
   - `test_rag_data_set1.py`

Search for:

- `OllamaLLM(model="mistral")`

And replace `"mistral"` with your model name (example: `"llama3.1:8b"`).

---

## Why local LLM responses can take a couple minutes

When you run locally, the model is running on **your own CPU/GPU**. Response time depends on:

- Your hardware (GPU vs CPU-only)
- How big the model is (7B vs 13B vs larger)
- How much context you retrieved (prompt size)

On many CPU-only laptops/desktops, it’s normal for an answer to take **~3–15 minutes** for larger prompts. GPUs can reduce this significantly.

---

## Local LLM vs AWS LLM (cons / trade-offs)

### Local LLM (Ollama) — cons

- **Slower** on typical CPU machines (often minutes per response)
- **Hardware limits**: big models may not fit in memory
- **More setup**: you must install Ollama + pull models yourself
- **Quality can vary** depending on which local model you choose

### AWS / hosted LLM — cons

- **Cost**: you pay per token / request
- **Privacy**: your prompts/context leave your machine (depends on provider + settings)
- **Internet dependency**: no connection → no answers
- **Provider lock-in**: APIs, quotas, and pricing can change

---

## Common issues

- **`data/` not found**
  - Create the folder and add PDFs, then run `python populate_database.py --reset`.

- **Model not found**
  - Run `ollama pull mistral` (or whichever model name you set in the code).

- **First run is slow**
  - Normal: the embedding model may download the first time, and Ollama warms up.

