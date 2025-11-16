"""
Vector store module for AmbedkarGPT.
Handles creation and querying of Chroma vector store.
"""

import os
import logging
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_vectorstore(documents: List[Document], embeddings: HuggingFaceEmbeddings,
                       persist_dir: str = CHROMA_PERSIST_DIR,
                       collection_name: str = CHROMA_COLLECTION_NAME) -> Chroma:
    """
    Create or load a Chroma vectorstore persisted to disk.
    If a persisted DB already exists in persist_dir, it will load it (so embeddings need not be re-created).
    Otherwise it will create from the provided documents and persist it.
    
    Args:
        documents (List[Document]): List of document chunks
        embeddings (HuggingFaceEmbeddings): Embeddings model
        persist_dir (str): Directory to persist the vector store
        collection_name (str): Name of the collection
        
    Returns:
        Chroma: Vector store
    """
    logger.info(f"Creating or loading vectorstore at: {persist_dir}")
    # Check if embeddings already exist
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        logger.info("Loading existing vectorstore from disk...")
        try:
            # Try to load existing collection
            vectordb = Chroma(persist_directory=persist_dir, collection_name=collection_name, embedding_function=embeddings)
            logger.info("Vectorstore loaded successfully.")
            return vectordb
        except Exception as e:
            logger.warning(f"Failed to load existing vectorstore, creating new one: {e}")
    else:
        logger.info("No existing vectorstore found, creating new one...")

    # If no documents provided and no existing vectorstore, we can't proceed
    if not documents:
        logger.error("No existing vectorstore found and no documents provided to create new one")
        raise ValueError("No existing vectorstore found and no documents provided to create new one")

    # Create from documents
    try:
        vectordb = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=persist_dir,
            collection_name=collection_name
        )
        logger.info("Vectorstore created and saved to disk.")
        return vectordb
    except Exception as e:
        logger.error(f"Failed to create Chroma vectorstore: {e}")
        raise


def search_similar_documents(vectorstore: Chroma, query: str, k: int = 3):
    """
    Search for similar documents in the vector store.
    
    Args:
        vectorstore (Chroma): Vector store
        query (str): Query text
        k (int): Number of similar documents to retrieve
        
    Returns:
        list: Similar documents
    """
    docs = vectorstore.similarity_search(query, k=k)
    return docs