"""
Text preprocessing module for AmbedkarGPT.
Handles loading text from file and splitting it into chunks.
"""

import os
from typing import List
import logging
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP, SPEECH_FILE

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_text(path: str = SPEECH_FILE) -> str:
    """
    Load the speech text from a file and return as a single string.
    
    Args:
        path (str): Path to the text file
        
    Returns:
        str: Content of the file
        
    Raises:
        FileNotFoundError: If the file is not found
    """
    logger.info(f"Loading text from file: {path}")
    if not os.path.exists(path):
        logger.error(f"File not found: {path}")
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    logger.info(f"Successfully loaded text from {path}, length: {len(text)} characters")
    return text


def split_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[Document]:
    """
    Split the text into chunks using RecursiveCharacterTextSplitter.
    Returns a list of langchain Document objects.
    
    Args:
        text (str): Text to split
        chunk_size (int): Size of each chunk
        chunk_overlap (int): Overlap between chunks
        
    Returns:
        List[Document]: List of document chunks
    """
    logger.info(f"Splitting text into chunks (size={chunk_size}, overlap={chunk_overlap})")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    # splitter.split_text returns list of strings; convert to Documents (keeps metadata empty now)
    chunks = splitter.split_text(text)
    documents = [Document(page_content=c) for c in chunks if c and c.strip()]
    logger.info(f"Created {len(documents)} document chunks from text")
    return documents