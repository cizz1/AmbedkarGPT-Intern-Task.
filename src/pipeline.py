"""
Pipeline module for AmbedkarGPTRAGPipeline.
Combines all components into a cohesive RAG pipeline.
"""

import os
import sys
import logging
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import SPEECH_FILE, CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME, RETRIEVE_K
from src.preprocessing import load_text, split_text
from src.embedder import create_embeddings
from src.vectorstore import create_vectorstore
from src.qa_chain import create_qa_chain

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AmbedkarGPTRAGPipeline:
    """Main pipeline class for AmbedkarGPTRAGPipeline RAG application."""
    
    def __init__(self):
        """Initialize the pipeline."""
        self.embeddings = None
        self.vectorstore = None
        self.qa_chain = None
        self.is_initialized = False
    
    def initialize(self):
        """
        Initialize the RAG pipeline.
        Loads embeddings, creates vector store, and sets up QA chain.
        Optimized to skip tokenization and chunking when embeddings are already available.
        """
        logger.info("Initializing AmbedkarGPTRAGPipeline RAG pipeline")
        
        # Initialize embeddings (local sentence-transformers)
        logger.info("Loading embedding model")
        self.embeddings = create_embeddings()
        
        # Check if embeddings already exist
        if os.path.exists(CHROMA_PERSIST_DIR) and os.listdir(CHROMA_PERSIST_DIR):
            logger.info("Found existing embeddings, loading vectorstore from disk...")
            logger.info("Skipping tokenization and chunking as embeddings are already available")
            self.vectorstore = create_vectorstore([], self.embeddings)
        else:
            logger.info("No existing embeddings found, processing text and creating new vectorstore...")
            # Load speech and create new embeddings
            try:
                text = load_text(SPEECH_FILE)
            except FileNotFoundError as e:
                logger.error(f"File not found: {SPEECH_FILE}")
                raise
                
            # Chunk the text
            documents = split_text(text)
            logger.info(f"Created {len(documents)} chunks.")
            
            # Create the Chroma vectorstore
            self.vectorstore = create_vectorstore(documents, self.embeddings)
        
        logger.info("Vectorstore ready.")
        
        # Build retrieval-qa chain using Ollama (mistral)
        logger.info("Initializing Ollama LLM and QA chain...")
        self.qa_chain = create_qa_chain(self.vectorstore)
        logger.info("QA chain initialized.")
        
        self.is_initialized = True
        logger.info("AmbedkarGPTRAGPipeline RAG pipeline initialized successfully")
    
    def ask_question(self, query: str) -> dict:
        """
        Ask a question and get an answer from the RAG pipeline.
        
        Args:
            query (str): The question to ask
            
        Returns:
            dict: Result containing answer and source documents
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
            
        logger.info(f"Processing query: {query}")
        
        # Run the QA chain
        try:
            logger.info("Invoking QA chain")
            result = self.qa_chain.invoke({"query": query})
            logger.info("QA chain completed successfully")
            return result
        except Exception as e:
            logger.error(f"Error while running QA chain: {e}")
            raise
    
    def interactive_cli(self):
        """
        Start an interactive CLI session.
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
            
        logger.info("Starting interactive CLI")
        print("\nAmbedkarGPTRAGPipeline ready. Type 'exit' or 'quit' to stop.\n")
        
        while True:
            query = input("Ask a question: ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit"):
                print("Goodbye.")
                break
                
            try:
                # Optionally show retrieved docs first (helpful for debugging / tests)
                retriever = self.vectorstore.as_retriever(search_kwargs={"k": RETRIEVE_K})
                retrieved_docs = retriever.invoke(query)
                logger.info(f"Retrieved {len(retrieved_docs)} documents")
                
                print("\n--- Retrieved contextual chunks (sources) ---")
                for i, d in enumerate(retrieved_docs, start=1):
                    snippet = d.page_content.strip().replace("\n", " ")
                    print(f"[{i}] {snippet[:400]}{'...' if len(snippet) > 400 else ''}\n")
                
                # Get answer
                result = self.ask_question(query)
                answer = result['result']
                
                print("\n--- Answer ---")
                print(answer)
                print("\n-------------------------------------------\n")
            except Exception as e:
                logger.error(f"Error processing query: {e}")
                print(f"Error: {e}")
                continue


def main():
    """Main function to run the RAG pipeline."""
    pipeline = AmbedkarGPTRAGPipeline()
    try:
        pipeline.initialize()
        pipeline.interactive_cli()
    except KeyboardInterrupt:
        print("\nGoodbye!")
    except Exception as e:
        logger.error(f"Error in main pipeline: {e}")
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()