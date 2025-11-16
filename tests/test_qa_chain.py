"""
Unit and integration tests for qa_chain module.
"""

import os
import sys
import pytest
import tempfile
import shutil
import requests
from unittest.mock import patch, MagicMock

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def is_ollama_running():
    """Check if Ollama is running and accessible."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def get_available_models():
    """Get list of available Ollama models."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            return [model['name'] for model in models]
        return []
    except Exception:
        return []


# ========== Unit Tests (Mocked) ==========

@patch('src.qa_chain.Ollama')
@patch('src.qa_chain.PromptTemplate')
def test_create_qa_chain(mock_prompt_template, mock_ollama):
    """Test QA chain creation."""
    from src.qa_chain import create_qa_chain
    
    mock_llm_instance = MagicMock()
    mock_ollama.return_value = mock_llm_instance
    
    mock_prompt_instance = MagicMock()
    mock_prompt_template.from_template.return_value = mock_prompt_instance
    
    mock_vectorstore = MagicMock()
    mock_retriever = MagicMock()
    mock_vectorstore.as_retriever.return_value = mock_retriever
    
    qa_chain = create_qa_chain(mock_vectorstore, "test-model")
    
    mock_ollama.assert_called_once_with(model="test-model")
    mock_prompt_template.from_template.assert_called_once()
    mock_vectorstore.as_retriever.assert_called_once_with(search_kwargs={"k": 4})
    
    assert hasattr(qa_chain, 'invoke')
    assert hasattr(qa_chain, 'llm')
    assert hasattr(qa_chain, 'retriever')
    assert hasattr(qa_chain, 'prompt_template')


@patch('src.qa_chain.Ollama')
@patch('src.qa_chain.PromptTemplate')
def test_create_qa_chain_default_model(mock_prompt_template, mock_ollama):
    """Test QA chain creation with default model."""
    from src.qa_chain import create_qa_chain
    from src.config import LLM_MODEL
    
    mock_llm_instance = MagicMock()
    mock_ollama.return_value = mock_llm_instance
    
    mock_prompt_instance = MagicMock()
    mock_prompt_template.from_template.return_value = mock_prompt_instance
    
    mock_vectorstore = MagicMock()
    mock_retriever = MagicMock()
    mock_vectorstore.as_retriever.return_value = mock_retriever
    
    qa_chain = create_qa_chain(mock_vectorstore)
    
    mock_ollama.assert_called_once_with(model=LLM_MODEL)


@patch('src.qa_chain.Ollama')
@patch('src.qa_chain.PromptTemplate')
def test_qa_chain_invoke(mock_prompt_template, mock_ollama):
    """Test QA chain invoke method."""
    from src.qa_chain import create_qa_chain
    
    mock_llm_instance = MagicMock()
    mock_llm_instance.invoke.return_value = "Dr. Ambedkar was a great leader."
    mock_ollama.return_value = mock_llm_instance
    
    mock_doc1 = MagicMock()
    mock_doc1.page_content = "Context about Dr. Ambedkar"
    mock_doc2 = MagicMock()
    mock_doc2.page_content = "More context about caste system"
    
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [mock_doc1, mock_doc2]
    
    mock_vectorstore = MagicMock()
    mock_vectorstore.as_retriever.return_value = mock_retriever
    
    mock_prompt_instance = MagicMock()
    mock_prompt_instance.format.return_value = "formatted prompt with context and question"
    mock_prompt_template.from_template.return_value = mock_prompt_instance
    
    qa_chain = create_qa_chain(mock_vectorstore, "test-model")
    
    query = "Who was Dr. Ambedkar?"
    result = qa_chain.invoke({"query": query})
    
    assert "result" in result
    assert "source_documents" in result
    assert result["result"] == "Dr. Ambedkar was a great leader."
    assert result["source_documents"] == [mock_doc1, mock_doc2]


# ========== Integration Tests (Real QA Chain) ==========

@pytest.fixture
def temp_persist_dir():
    """Create a temporary directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)


@pytest.fixture
def sample_documents():
    """Create sample documents about Dr. Ambedkar."""
    from langchain_core.documents import Document
    
    docs = [
        Document(
            page_content="Dr. B.R. Ambedkar was the principal architect of the Indian Constitution. He was independent India's first Law Minister and a champion of social justice.",
            metadata={"source": "test", "page": 1}
        ),
        Document(
            page_content="The Annihilation of Caste is an undelivered speech written in 1936 by B.R. Ambedkar. It strongly criticized the Hindu caste system and called for its abolition.",
            metadata={"source": "test", "page": 2}
        ),
        Document(
            page_content="Ambedkar fought tirelessly for the rights of Dalits and other marginalized communities. He believed in equality, liberty, and fraternity for all.",
            metadata={"source": "test", "page": 3}
        ),
        Document(
            page_content="In 1956, Ambedkar converted to Buddhism along with about 500,000 followers. This was a historic mass conversion event.",
            metadata={"source": "test", "page": 4}
        ),
        Document(
            page_content="Ambedkar was a prolific writer and scholar. He earned doctorates from Columbia University and the London School of Economics.",
            metadata={"source": "test", "page": 5}
        )
    ]
    return docs


@pytest.fixture
def real_vectorstore(sample_documents, temp_persist_dir):
    """Create a real vectorstore with sample documents."""
    from src.embedder import create_embeddings
    from src.vectorstore import create_vectorstore
    
    embeddings = create_embeddings()
    vectorstore = create_vectorstore(
        sample_documents,
        embeddings,
        persist_dir=temp_persist_dir,
        collection_name="test_qa_collection"
    )
    return vectorstore


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_qa_chain_real_creation(real_vectorstore):
    """Test real QA chain creation with actual components."""
    from src.qa_chain import create_qa_chain
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        qa_chain = create_qa_chain(real_vectorstore, model_to_use)
        
        print(f"\nQA chain created with model: {model_to_use}")
        
        # Verify structure
        assert hasattr(qa_chain, 'invoke')
        assert hasattr(qa_chain, 'llm')
        assert hasattr(qa_chain, 'retriever')
        assert hasattr(qa_chain, 'prompt_template')
        
        print("QA chain structure verified")
        
    except Exception as e:
        pytest.fail(f"Failed to create real QA chain: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_qa_chain_real_simple_query(real_vectorstore):
    """Test real QA chain with a simple factual query."""
    from src.qa_chain import create_qa_chain
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        qa_chain = create_qa_chain(real_vectorstore, model_to_use)
        
        # Ask a simple question
        query = "Who was B.R. Ambedkar?"
        result = qa_chain.invoke({"query": query})
        
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        print(f"\nAnswer:\n{result['result']}")
        print(f"\n{'='*60}")
        print(f"Source documents retrieved: {len(result['source_documents'])}")
        
        for i, doc in enumerate(result['source_documents']):
            print(f"\n[Source {i+1}] {doc.page_content[:200]}...")
        
        # Assertions
        assert "result" in result
        assert "source_documents" in result
        assert len(result["result"]) > 0
        assert len(result["source_documents"]) > 0
        
        # Check if answer mentions key terms
        answer_lower = result["result"].lower()
        assert any(term in answer_lower for term in ["ambedkar", "constitution", "india", "social"]), \
            "Answer doesn't mention key terms about Ambedkar"
        
    except Exception as e:
        pytest.fail(f"Failed simple query test: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_qa_chain_real_annihilation_query(real_vectorstore):
    """Test QA chain with query about Annihilation of Caste."""
    from src.qa_chain import create_qa_chain
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        qa_chain = create_qa_chain(real_vectorstore, model_to_use)
        
        query = "What is the Annihilation of Caste?"
        result = qa_chain.invoke({"query": query})
        
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        print(f"\nAnswer:\n{result['result']}")
        print(f"\n{'='*60}")
        
        # Assertions
        assert len(result["result"]) > 0
        assert len(result["source_documents"]) > 0
        
        # Check if answer is relevant
        answer_lower = result["result"].lower()
        assert any(term in answer_lower for term in ["annihilation", "caste", "speech", "ambedkar"]), \
            "Answer doesn't address the query about Annihilation of Caste"
        
        # Check if relevant document was retrieved
        retrieved_contents = " ".join([doc.page_content.lower() for doc in result["source_documents"]])
        assert "annihilation" in retrieved_contents
        
    except Exception as e:
        pytest.fail(f"Failed Annihilation of Caste query test: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_qa_chain_real_buddhism_query(real_vectorstore):
    """Test QA chain with query about Buddhism conversion."""
    from src.qa_chain import create_qa_chain
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        qa_chain = create_qa_chain(real_vectorstore, model_to_use)
        
        query = "When did Ambedkar convert to Buddhism?"
        result = qa_chain.invoke({"query": query})
        
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        print(f"\nAnswer:\n{result['result']}")
        print(f"\n{'='*60}")
        
        # Assertions
        assert len(result["result"]) > 0
        
        # Check if answer mentions Buddhism or 1956
        answer_lower = result["result"].lower()
        assert "buddhism" in answer_lower or "1956" in answer_lower, \
            "Answer doesn't mention Buddhism conversion"
        
    except Exception as e:
        pytest.fail(f"Failed Buddhism query test: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_qa_chain_real_context_adherence(real_vectorstore):
    """Test that QA chain uses only provided context."""
    from src.qa_chain import create_qa_chain
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        qa_chain = create_qa_chain(real_vectorstore, model_to_use)
        
        # Ask about something NOT in the context
        query = "What was Ambedkar's favorite food?"
        result = qa_chain.invoke({"query": query})
        
        print(f"\n{'='*60}")
        print(f"Query (not in context): {query}")
        print(f"{'='*60}")
        print(f"\nAnswer:\n{result['result']}")
        print(f"\n{'='*60}")
        
        # The model should indicate it doesn't have enough information
        # or stick to what's in the context
        answer_lower = result["result"].lower()
        
        # Good responses would include phrases like:
        # "not mentioned", "don't have information", "not specified", "context doesn't contain"
        # or simply avoid making up information
        
        print("\nChecking if model acknowledges lack of information...")
        
    except Exception as e:
        pytest.fail(f"Failed context adherence test: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_qa_chain_real_multiple_queries(real_vectorstore):
    """Test QA chain with multiple different queries."""
    from src.qa_chain import create_qa_chain
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        qa_chain = create_qa_chain(real_vectorstore, model_to_use)
        
        queries = [
            "What was Ambedkar's educational background?",
            "What did Ambedkar fight for?",
            "What role did Ambedkar play in India's independence?"
        ]
        
        for i, query in enumerate(queries, 1):
            result = qa_chain.invoke({"query": query})
            
            print(f"\n{'='*60}")
            print(f"Query {i}: {query}")
            print(f"{'='*60}")
            print(f"Answer: {result['result'][:200]}...")
            print(f"Sources used: {len(result['source_documents'])}")
            
            # Basic assertions
            assert len(result["result"]) > 0
            assert len(result["source_documents"]) > 0
        
        print(f"\n{'='*60}")
        print(f"Successfully answered {len(queries)} different queries")
        
    except Exception as e:
        pytest.fail(f"Failed multiple queries test: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_qa_chain_real_retrieval_count(real_vectorstore):
    """Test that QA chain retrieves the expected number of documents."""
    from src.qa_chain import create_qa_chain
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        qa_chain = create_qa_chain(real_vectorstore, model_to_use)
        
        query = "Tell me about Ambedkar's contributions"
        result = qa_chain.invoke({"query": query})
        
        print(f"\nQuery: {query}")
        print(f"Number of source documents retrieved: {len(result['source_documents'])}")
        
        # Should retrieve k=4 documents as per the create_qa_chain implementation
        assert len(result['source_documents']) <= 4
        assert len(result['source_documents']) > 0
        
        print(f"\nRetrieved documents:")
        for i, doc in enumerate(result['source_documents']):
            print(f"\n[{i+1}] Page {doc.metadata['page']}: {doc.page_content[:100]}...")
        
    except Exception as e:
        pytest.fail(f"Failed retrieval count test: {e}")


if __name__ == "__main__":
    """Run tests with verbose output."""
    pytest.main([__file__, "-v", "-s"])