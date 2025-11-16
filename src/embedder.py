"""
Embedding module for AmbedkarGPT.
Handles creation of embeddings using HuggingFace models.
"""

import logging
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import EMBEDDING_MODEL

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_embeddings(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """
    Initialize HuggingFaceEmbeddings. This will load the model locally (sentence-transformers).
    Make sure sentence-transformers and torch are installed.
    
    Args:
        model_name (str): Name of the embedding model to use
        
    Returns:
        HuggingFaceEmbeddings: Embeddings model
    """
    logger.info(f"Initializing HuggingFaceEmbeddings with model: {model_name}")
    try:
        hf = HuggingFaceEmbeddings(model_name=model_name)
        logger.info("HuggingFaceEmbeddings initialized successfully")
        return hf
    except Exception as e:
        logger.error(f"Failed to initialize HuggingFaceEmbeddings: {e}")
        raise