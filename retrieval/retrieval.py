import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from langchain_azure_ai.embeddings import AzureAIEmbeddingsModel
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    """Configuration parameters for the retrieval process."""

    # Azure AI Search (RBAC auth via managed identity)
    azure_search_endpoint: Optional[str] = None
    azure_search_index_name: str = "ingestion-pipeline"

    # Azure AI Foundry embeddings
    azure_ai_endpoint: Optional[str] = None
    azure_ai_credential: Optional[str] = None
    embedding_model_name: str = "text-embedding-3-small"

    # Field names in the Azure AI Search index
    content_field_name: str = "content"
    vector_field_name: str = "embedding"

    log_level: int = logging.INFO


class Retrieval:
    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        logging.basicConfig(level=self.config.log_level)
        self._embeddings = AzureAIEmbeddingsModel(
            endpoint=self.config.azure_ai_endpoint or os.environ["AZURE_AI_ENDPOINT"],
            credential=self.config.azure_ai_credential or os.environ["AZURE_AI_CREDENTIAL"],
            model=self.config.embedding_model_name,
        )
        credential = DefaultAzureCredential()
        endpoint = self.config.azure_search_endpoint or os.environ["AZURE_SEARCH_ENDPOINT"]
        self._search_client = SearchClient(
            endpoint=endpoint,
            index_name=self.config.azure_search_index_name,
            credential=credential,
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        """
        Retrieves relevant documents from Azure AI Search based on the query.
        Uses azure-search-documents SearchClient directly with DefaultAzureCredential.
        """
        logger.info(f"Recuperando documentos para la consulta: {query}")

        # Generate embedding for the query
        query_vector = self._embeddings.embed_query(query)

        # Build a vectorized query
        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=top_k,
            fields=self.config.vector_field_name,
        )

        # Execute the search — explicitly select all fields except the vector
        results = self._search_client.search(
            search_text=None,
            vector_queries=[vector_query],
            select=["id", "content", "source_blob", "chunk_index",
                    "page_start", "page_end", "section_heading", "total_pages"],
            top=top_k,
        )

        # Convert results to LangChain Document objects
        documents = []
        for result in results:
            row = dict(result)
            content = row.pop(self.config.content_field_name, "")
            row.pop(self.config.vector_field_name, None)
            documents.append(Document(page_content=content, metadata=row))

        logger.info(f"Se recuperaron {len(documents)} documentos")
        return documents

    def invoke(self, input: object, top_k: int = 5) -> list[Document]:
        """Compatibility adapter so `Retrieval` can be used like a chain.

        Accepts either a raw query string or a dict containing a `question`
        key and forwards to `retrieve`.
        """
        if isinstance(input, dict):
            query = input.get("question") or input.get("input")
            if query is None:
                raise ValueError("invoke() recibió un dict sin clave 'question' o 'input'")
        else:
            query = str(input)

        return self.retrieve(query, top_k=top_k)
