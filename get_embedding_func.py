from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_func():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")