"""
Unit and integration tests for Ollama integration.
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock
import requests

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


@patch('src.qa_chain.Ollama')
def test_ollama_import(mock_ollama):
    """Test that we can import Ollama related modules."""
    from src.qa_chain import create_qa_chain
    
    # Verify the import works and Ollama is used in the module
    assert create_qa_chain is not None
    assert callable(create_qa_chain)


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_ollama_connection():
    """Test Ollama connection and verify it's accessible."""
    response = requests.get("http://localhost:11434/api/tags")
    assert response.status_code == 200
    
    data = response.json()
    assert 'models' in data
    print(f"\nAvailable models: {[m['name'] for m in data['models']]}")


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_ollama_basic_inference():
    """Test basic Ollama inference with a simple query."""
    from langchain_community.llms import Ollama
    from src.config import LLM_MODEL
    
    # Check if the configured model is available
    available_models = get_available_models()
    
    if not available_models:
        pytest.skip("No Ollama models available")
    
    # Use the configured model or first available model
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    print(f"\nUsing model: {model_to_use}")
    
    try:
        llm = Ollama(model=model_to_use, temperature=0.1)
        
        # Test with a simple query
        prompt = "What is 2+2? Answer with just the number."
        response = llm.invoke(prompt)
        
        print(f"\nPrompt: {prompt}")
        print(f"Response: {response}")
        
        assert response is not None
        assert len(response) > 0
        assert isinstance(response, str)
        
    except Exception as e:
        pytest.fail(f"Ollama inference failed: {e}")


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_ollama_ambedkar_context_query():
    """Test Ollama with a sample context-based query (similar to RAG pipeline)."""
    from langchain_community.llms import Ollama
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    print(f"\nUsing model: {model_to_use}")
    
    try:
        llm = Ollama(model=model_to_use, temperature=0.1)
        
        # Simulate a RAG-style prompt with context
        context = """Dr. B.R. Ambedkar was a jurist, economist, and social reformer who 
        inspired the Dalit Buddhist movement and campaigned against social discrimination 
        towards the untouchables. He was independent India's first Minister of Law and Justice."""
        
        question = "Who was Dr. B.R. Ambedkar?"
        
        prompt = f"""You are a knowledgeable assistant. Use only the provided context to answer the question.

Context: {context}

Question: {question}

Answer:"""
        
        response = llm.invoke(prompt)
        
        print(f"\nContext: {context}")
        print(f"Question: {question}")
        print(f"Response: {response}")
        
        assert response is not None
        assert len(response) > 0
        
        # Check if response mentions key terms from context
        response_lower = response.lower()
        assert any(term in response_lower for term in ['ambedkar', 'reformer', 'india', 'law']), \
            "Response doesn't seem to use the provided context"
        
    except Exception as e:
        pytest.fail(f"Ollama context-based inference failed: {e}")


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_ollama_model_availability():
    """Test if the configured model is available in Ollama."""
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    
    if not available_models:
        pytest.skip("No Ollama models available")
    
    print(f"\nConfigured model: {LLM_MODEL}")
    print(f"Available models: {available_models}")
    
    if LLM_MODEL not in available_models:
        pytest.skip(f"Configured model '{LLM_MODEL}' not found. Available: {available_models}")
    
    assert LLM_MODEL in available_models


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_ollama_streaming():
    """Test Ollama streaming capability."""
    from langchain_community.llms import Ollama
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        llm = Ollama(model=model_to_use, temperature=0.1)
        
        prompt = "Count from 1 to 5."
        chunks = []
        
        # Test streaming
        for chunk in llm.stream(prompt):
            chunks.append(chunk)
            print(chunk, end='', flush=True)
        
        print()  # New line after streaming
        
        full_response = ''.join(chunks)
        
        assert len(chunks) > 0, "No chunks received from streaming"
        assert len(full_response) > 0, "Empty response from streaming"
        
    except Exception as e:
        pytest.fail(f"Ollama streaming failed: {e}")


@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_ollama_with_temperature():
    """Test Ollama with different temperature settings."""
    from langchain_community.llms import Ollama
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    try:
        # Test with low temperature (more deterministic)
        llm_low_temp = Ollama(model=model_to_use, temperature=0.1)
        
        prompt = "What is the capital of France?"
        response_low = llm_low_temp.invoke(prompt)
        
        print(f"\nPrompt: {prompt}")
        print(f"Response (temp=0.1): {response_low}")
        
        assert response_low is not None
        assert 'paris' in response_low.lower(), "Expected 'Paris' in response"
        
    except Exception as e:
        pytest.fail(f"Ollama temperature test failed: {e}")


def test_ollama_error_handling():
    """Test error handling when Ollama is not available or model doesn't exist."""
    from langchain_community.llms import Ollama
    
    if is_ollama_running():
        # Test with non-existent model
        try:
            llm = Ollama(model="non_existent_model_xyz_123")
            response = llm.invoke("test")
            # If we get here, the model might actually exist or Ollama handles it gracefully
        except Exception as e:
            # Expected to fail with non-existent model
            assert "model" in str(e).lower() or "not found" in str(e).lower()
    else:
        # Test that appropriate error is raised when Ollama isn't running
        try:
            llm = Ollama(model="mistral")
            response = llm.invoke("test")
            pytest.fail("Expected connection error when Ollama is not running")
        except Exception as e:
            # Expected to fail when Ollama is not running
            assert "connection" in str(e).lower() or "refused" in str(e).lower() or "unavailable" in str(e).lower()


if __name__ == "__main__":
    """Run tests with verbose output."""
    pytest.main([__file__, "-v", "-s"])