import argparse
from langchain_chroma import Chroma                        
from langchain_core.prompts import ChatPromptTemplate        
from langchain_ollama import OllamaLLM

from get_embedding_func import get_embedding_func

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

CONFIRMATION_QUESTION_RESPONSE_TEMPLATE = """
You are a strict evaluator.

Your job is to determine whether the assistant's answer correctly answers the user's question.

---

User Question:
{question}

Assistant Answer:
{response}

---

Evaluate how well the answer addresses the question.

Scoring rules:
1.0 = The answer directly and correctly answers the question.
0.7-0.9 = Mostly correct but missing minor details.
0.4-0.6 = Partially answers the question.
0.1-0.3 = Barely related to the question.
0.0 = Completely unrelated or incorrect.

Respond with ONLY a decimal number between 0 and 1.
Do NOT include explanations.
"""

CONFIRMATION_CONTEXT_RESPONSE_TEMPLATE = """
You are a strict evaluator.

Your job is to determine whether the assistant's answer is supported by the provided context documents.

---

Context:
{context}

Assistant Answer:
{response}

---

Evaluate how much of the answer is supported by the context.

Scoring rules:
1.0 = Fully supported by the context.
0.7-0.9 = Mostly supported but includes minor assumptions.
0.4-0.6 = Partially supported.
0.1-0.3 = Weakly supported.
0.0 = Not supported at all.

Respond with ONLY a decimal number between 0 and 1.
Do NOT include explanations.
"""

ERROR_RESPONSE_TEMPLATE = """
You are an assistant responsible for correcting unreliable answers.

The previous response may be incorrect or unsupported.

---

User Question:
{question}

Assistant's Previous Answer:
{response}

---

The previous answer cannot be trusted.

Generate a helpful response that:
- Politely explains that the answer may be incorrect or unsupported.
- Avoids repeating incorrect information.
- Either asks the user for clarification OR suggests providing more context.

Guidelines:
- Be clear and professional.
- Do NOT invent new facts.
- Do NOT assume information that is not known.

Return only the corrected response that should be shown to the user. Do NOT include any mention of the previous answer in the returned text.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text)


def query_rag(query_text: str):
    embedding_func = get_embedding_func()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_func)

    results = db.similarity_search_with_score(query_text, k=5)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    model = OllamaLLM(model="mistral")
    response_text = model.invoke(prompt)

    sources = [doc.metadata.get("id", None) for doc, _score in results]
    query_confirmation(query_text, context_text, response_text, sources, model)
    return response_text


def query_confirmation(query_text: str, context_text: str, response_text: str, sources: list, model: OllamaLLM):
    question_answer_score = query_question_answer_confirmation(query_text, response_text, model)
    context_answer_score = query_context_answer_confirmation(context_text, response_text, model)

    if abs(question_answer_score - context_answer_score) > 0.4:
        final_score = min(question_answer_score, context_answer_score) * 0.5
    else:
        final_score = (question_answer_score + context_answer_score) / 2

    if final_score < 0.6:
        error_response_text = query_context_out_range(query_text, response_text, model)

        formatted_result = (
            f"Response: {error_response_text}\n"
            f"Question: {query_text}\n"
            f"Question-Answer Score: {question_answer_score}\n"
            f"Context-Answer Score: {context_answer_score}\n"
            f"Final Credibility Score: {final_score}\n"
            f"Sources: {sources}"
        )
    else:
        formatted_result = (
            f"Response: {response_text}\n"
            f"Question-Answer Score: {question_answer_score}\n"
            f"Context-Answer Score: {context_answer_score}\n"
            f"Final Credibility Score: {final_score}\n"
            f"Sources: {sources}"
        )

    print(formatted_result)
    return


def query_question_answer_confirmation(query_text: str, response_text: str, model: OllamaLLM):
    verification_template = ChatPromptTemplate.from_template(CONFIRMATION_QUESTION_RESPONSE_TEMPLATE)
    prompt = verification_template.format(question=query_text, response=response_text)
    
    evaluation_response_text = model.invoke(prompt)
    
    evaluation_result_str_cleaned = evaluation_response_text.strip().lower()
    
    try:
        score = float(evaluation_result_str_cleaned)
    except ValueError:
        score = 0.0
        
    return score


def query_context_answer_confirmation(context_text: str, response_text: str, model: OllamaLLM):
    verification_template = ChatPromptTemplate.from_template(CONFIRMATION_CONTEXT_RESPONSE_TEMPLATE)
    prompt = verification_template.format(context=context_text, response=response_text)
    
    evaluation_response_text = model.invoke(prompt)
    
    evaluation_result_str_cleaned = evaluation_response_text.strip().lower()
    
    try:
        score = float(evaluation_result_str_cleaned)
    except ValueError:
        score = 0.0
        
    return score


def query_context_out_range(query_text: str, response_text: str, model: OllamaLLM):
    verification_template = ChatPromptTemplate.from_template(ERROR_RESPONSE_TEMPLATE)
    prompt = verification_template.format(question=query_text, response=response_text)
    
    error_response_text = model.invoke(prompt)
    return error_response_text

if __name__ == "__main__":
    main()