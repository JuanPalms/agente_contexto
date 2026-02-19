import os
from typing import Any, Dict

from graph.state import GraphState
from retrieval import Retrieval, RetrievalConfig

retrieval_config = RetrievalConfig(
    azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
    azure_search_index_name=os.getenv("AZURE_SEARCH_INDEX_NAME", "ingestion-pipeline"),
    embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small"),
)

retriever = Retrieval(retrieval_config)


def retrieve(state: GraphState) -> Dict[str, Any]:
    question = state.get("question", "")
    retrieval_attempts = state.get("retrieval_attempts", 0)

    # En el primer intento usa TOP_K, en el retry usa TOP_K_RETRY
    if retrieval_attempts == 0:
        top_k = int(os.getenv("TOP_K", "3"))
        print(f"-----PRIMER INTENTO DE RETRIEVAL: TOP_K={top_k}-----")
    else:
        top_k = int(os.getenv("TOP_K_RETRY", "10"))
        print(f"-----RETRY DE RETRIEVAL: TOP_K_RETRY={top_k}-----")

    documents = retriever.invoke(question, top_k=top_k)

    # Incrementar el contador de intentos
    new_retrieval_attempts = retrieval_attempts + 1

    return {
        "documents": documents,
        "question": question,
        "retrieval_attempts": new_retrieval_attempts
    }

