"""
Question-Answering chain module for AmbedkarGPT.
Handles creation of QA chain using Ollama and LangChain.
"""

import logging
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import LLM_MODEL

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_qa_chain(vectorstore: Chroma, llm_model_name: str = LLM_MODEL):
    """
    Build a QA chain using Ollama (mistral) and the vectorstore's retriever.
    Returns the chain object.
    
    Args:
        vectorstore (Chroma): Vector store
        llm_model_name (str): Name of the LLM model to use
        
    Returns:
        QA chain object
    """
    logger.info(f"Building QA chain with Ollama model: {llm_model_name}")
    # Create an Ollama LLM instance (requires local ollama & pulled model 'mistral')
    try:
        llm = Ollama(model=llm_model_name)
        logger.info("Ollama LLM initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize Ollama LLM. Make sure Ollama is installed and '{llm_model_name}' pulled: {e}")
        raise

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    logger.info(f"Retriever created with k=4")

    # Define system prompt
    system_prompt = """You are a knowledgeable assistant specializing in Dr. B.R. Ambedkar's "The Annihilation of Caste" speech. 
Use only the provided context chunks to answer questions. Do not make up information or use external knowledge. 
If the context doesn't contain enough information to answer the question, say so. 
Always base your responses strictly on the provided chunks."""

    # Create prompt template
    prompt_template = PromptTemplate.from_template(
        f"{system_prompt}\n\nContext: {{context}}\n\nQuestion: {{question}}\n\nAnswer:"
    )
    logger.info("Prompt template created with system instructions")

    # Simple implementation without RetrievalQA
    logger.info("Using simplified QA chain implementation")
    
    class SimpleQAChain:
        def __init__(self, llm, retriever, prompt_template):
            self.llm = llm
            self.retriever = retriever
            self.prompt_template = prompt_template
        
        def invoke(self, inputs):
            query = inputs.get("query", "")
            # Get relevant documents
            docs = self.retriever.invoke(query)
            # Create context from documents
            context = "\n\n".join([doc.page_content for doc in docs])
            # Format prompt
            prompt = self.prompt_template.format(context=context, question=query)
            # Get response from LLM
            response = self.llm.invoke(prompt)
            return {"result": response, "source_documents": docs}
    
    return SimpleQAChain(llm, retriever, prompt_template)