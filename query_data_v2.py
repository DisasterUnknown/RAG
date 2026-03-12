import argparse
import json
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from get_embedding_func import get_embedding_func

CHROMA_PATH = "chroma"

# Combined prompt template for answering + scoring
COMBINED_PROMPT = """
You are a strict evaluator and assistant.

Task:
1. Answer the user's question based on the context below.
2. Score your answer against the question (0.0-1.0).
3. Score your answer against the context (0.0-1.0).
4. If score < 0.6, rewrite answer politely to clarify or ask for more info.

Context:
{context}

Question:
{question}

Instructions:
- Respond in JSON format only:
{{
    "answer": "...",
    "question_score": 0.0,
    "context_score": 0.0,
    "final_answer": "..."
}}
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_rag(args.query_text)

def query_rag(query_text: str):
    embedding_func = get_embedding_func()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_func)

    # Only take top 5 chunks to save time
    results = db.similarity_search_with_score(query_text, k=5)
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in results])
    sources = [doc.metadata.get("id", None) for doc, _ in results]

    prompt_template = ChatPromptTemplate.from_template(COMBINED_PROMPT)
    prompt = prompt_template.format(context=context_text, question=query_text)

    model = OllamaLLM(model="mistral")
    response_json = model.invoke(prompt)
    
    try:
        response = json.loads(response_json)
    except:
        response = {
            "answer": response_json,
            "question_score": 0.0,
            "context_score": 0.0,
            "final_answer": response_json
        }

    final_result = (
        f"Response: {response['answer']}\n"
        f"Question-Answer Score: {response['question_score']}\n"
        f"Context-Answer Score: {response['context_score']}\n"
        f"Sources: {sources}"
    )
    
    print(final_result)
    
    
if __name__ == "__main__":
    main()