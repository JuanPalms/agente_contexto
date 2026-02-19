#!/usr/bin/env python3
"""Test script to verify retrieval module works correctly."""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

from retrieval.retrieval import Retrieval, RetrievalConfig

def test_retrieval_initialization():
    """Test that Retrieval can be initialized with proper config."""
    config = RetrievalConfig(
        azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
        azure_search_index_name=os.getenv("AZURE_SEARCH_INDEX_NAME", "ingestion-pipeline"),
        embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-3-small"),
    )

    print("RetrievalConfig initialized successfully")
    print(f"  - Azure Search Endpoint: {config.azure_search_endpoint}")
    print(f"  - Azure Search Index: {config.azure_search_index_name}")
    print(f"  - Embedding Model: {config.embedding_model_name}")

    retrieval = Retrieval(config)
    print("Retrieval object initialized successfully")
    return retrieval

if __name__ == "__main__":
    try:
        retrieval = test_retrieval_initialization()
        print("\nAll initialization tests passed!")
        print(f"Retriever is ready to use: {retrieval}")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
