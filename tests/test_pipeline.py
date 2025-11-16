"""
Unit and integration tests for pipeline module.
"""

import os
import sys
import pytest
import tempfile
import shutil
import requests
from unittest.mock import patch, MagicMock
from io import StringIO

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

@patch('src.pipeline.os.path.exists')
@patch('src.pipeline.os.listdir')
@patch('src.pipeline.create_embeddings')
@patch('src.pipeline.create_vectorstore')
@patch('src.pipeline.create_qa_chain')
@patch('src.pipeline.load_text')
@patch('src.pipeline.split_text')
def test_pipeline_initialization(mock_split_text, mock_load_text, mock_create_qa_chain, 
                                mock_create_vectorstore, mock_create_embeddings,
                                mock_listdir, mock_exists):
    """Test pipeline initialization."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    
    mock_exists.return_value = False
    mock_listdir.return_value = []
    
    mock_embeddings = MagicMock()
    mock_create_embeddings.return_value = mock_embeddings
    
    mock_vectorstore = MagicMock()
    mock_create_vectorstore.return_value = mock_vectorstore
    
    mock_qa_chain = MagicMock()
    mock_create_qa_chain.return_value = mock_qa_chain
    
    mock_text = "test text"
    mock_load_text.return_value = mock_text
    
    mock_documents = [MagicMock()]
    mock_split_text.return_value = mock_documents
    
    pipeline = AmbedkarGPTRAGPipeline()
    pipeline.initialize()
    
    assert pipeline.is_initialized == True
    assert pipeline.embeddings == mock_embeddings
    assert pipeline.vectorstore == mock_vectorstore
    assert pipeline.qa_chain == mock_qa_chain
    
    mock_create_embeddings.assert_called_once()
    mock_load_text.assert_called_once_with("speech.txt")
    mock_split_text.assert_called_once_with(mock_text)
    mock_create_vectorstore.assert_called_once_with(mock_documents, mock_embeddings)
    mock_create_qa_chain.assert_called_once_with(mock_vectorstore)


@patch('src.pipeline.os.path.exists')
@patch('src.pipeline.os.listdir')
@patch('src.pipeline.create_embeddings')
@patch('src.pipeline.create_vectorstore')
@patch('src.pipeline.create_qa_chain')
@patch('src.pipeline.load_text')
@patch('src.pipeline.split_text')
def test_pipeline_initialization_with_existing_embeddings(mock_split_text, mock_load_text, mock_create_qa_chain, 
                                                        mock_create_vectorstore, mock_create_embeddings,
                                                        mock_listdir, mock_exists):
    """Test pipeline initialization with existing embeddings."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    
    mock_exists.return_value = True
    mock_listdir.return_value = ["some_file"]
    
    mock_embeddings = MagicMock()
    mock_create_embeddings.return_value = mock_embeddings
    
    mock_vectorstore = MagicMock()
    mock_create_vectorstore.return_value = mock_vectorstore
    
    mock_qa_chain = MagicMock()
    mock_create_qa_chain.return_value = mock_qa_chain
    
    pipeline = AmbedkarGPTRAGPipeline()
    pipeline.initialize()
    
    assert pipeline.is_initialized == True
    mock_load_text.assert_not_called()
    mock_split_text.assert_not_called()
    mock_create_vectorstore.assert_called_once_with([], mock_embeddings)


def test_ask_question_without_initialization():
    """Test asking a question without initialization."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    
    pipeline = AmbedkarGPTRAGPipeline()
    with pytest.raises(RuntimeError, match="Pipeline not initialized"):
        pipeline.ask_question("test question")


def test_interactive_cli_without_initialization():
    """Test starting interactive CLI without initialization."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    
    pipeline = AmbedkarGPTRAGPipeline()
    with pytest.raises(RuntimeError, match="Pipeline not initialized"):
        pipeline.interactive_cli()


# ========== Integration Tests (Real Pipeline) ==========

@pytest.fixture
def temp_speech_file():
    """Create a temporary speech file for testing."""
    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
    
    # Sample content about Dr. Ambedkar
    content = """
Dr. B.R. Ambedkar: Architect of Modern India

Dr. Bhimrao Ramji Ambedkar was born on April 14, 1891. He was a jurist, economist, politician and social reformer who inspired the Dalit Buddhist movement and campaigned against social discrimination towards the untouchables (Dalits).

The Annihilation of Caste

"The Annihilation of Caste" is an undelivered speech written in 1936 by B. R. Ambedkar. He wrote it as the presidential address for the Jat-Pat Todak Mandal's annual conference in Lahore. However, due to the contents of the speech, the conference was eventually cancelled.

The speech strongly criticized the Hindu caste system and called for inter-caste marriages and the destruction of the caste system. Ambedkar argued that caste was not merely a division of labor but a graded system of hierarchy.

Constitution of India

Ambedkar was appointed as the Chairman of the Constitution Drafting Committee. He is widely recognized as the "Father of the Indian Constitution." The Constitution of India was adopted on 26th November 1949 and came into effect on 26th January 1950.

Social Justice

Ambedkar fought for the rights of Dalits and other marginalized communities throughout his life. He believed in equality, liberty, and fraternity. He famously said, "I measure the progress of a community by the degree of progress which women have achieved."

Conversion to Buddhism

On 14 October 1956, Ambedkar converted to Buddhism along with about 500,000 of his followers. This mass conversion event took place in Nagpur. He felt that Buddhism was the only way to escape the rigid caste system of Hinduism.

Education and Scholarship

Ambedkar earned doctorates from Columbia University and the London School of Economics. He was a prolific writer and scholar, authoring several books on economics, sociology, and anthropology.

Legacy

Dr. Ambedkar passed away on 6 December 1956. His birthday, April 14, is celebrated as Ambedkar Jayanti in India. He remains an inspiration for millions fighting for social justice and equality.
"""
    
    temp_file.write(content)
    temp_file.close()
    
    yield temp_file.name
    
    # Cleanup
    os.unlink(temp_file.name)


@pytest.fixture
def temp_persist_dir():
    """Create a temporary directory for embeddings."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)


@pytest.mark.integration
def test_pipeline_real_initialization(temp_speech_file, temp_persist_dir, monkeypatch):
    """Test real pipeline initialization with actual components."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    
    # Patch config to use our temp files
    monkeypatch.setattr('src.pipeline.SPEECH_FILE', temp_speech_file)
    monkeypatch.setattr('src.pipeline.CHROMA_PERSIST_DIR', temp_persist_dir)
    
    try:
        pipeline = AmbedkarGPTRAGPipeline()
        pipeline.initialize()
        
        print(f"\nPipeline initialized successfully")
        print(f"Speech file: {temp_speech_file}")
        print(f"Persist dir: {temp_persist_dir}")
        
        # Verify pipeline components
        assert pipeline.is_initialized == True
        assert pipeline.embeddings is not None
        assert pipeline.vectorstore is not None
        
        # Verify vectorstore has documents
        collection = pipeline.vectorstore._collection
        doc_count = collection.count()
        print(f"Documents in vectorstore: {doc_count}")
        assert doc_count > 0
        
        print(f"Pipeline initialization test passed!")
        
    except Exception as e:
        pytest.fail(f"Failed to initialize real pipeline: {e}")


@pytest.mark.integration
def test_pipeline_real_load_existing(temp_speech_file, temp_persist_dir, monkeypatch):
    """Test loading existing vectorstore without reprocessing."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    
    monkeypatch.setattr('src.pipeline.SPEECH_FILE', temp_speech_file)
    monkeypatch.setattr('src.pipeline.CHROMA_PERSIST_DIR', temp_persist_dir)
    
    try:
        # First initialization - creates vectorstore
        pipeline1 = AmbedkarGPTRAGPipeline()
        pipeline1.initialize()
        
        doc_count1 = pipeline1.vectorstore._collection.count()
        print(f"\nFirst initialization - Documents: {doc_count1}")
        
        # Second initialization - should load existing
        pipeline2 = AmbedkarGPTRAGPipeline()
        pipeline2.initialize()
        
        doc_count2 = pipeline2.vectorstore._collection.count()
        print(f"Second initialization - Documents: {doc_count2}")
        
        # Should have same number of documents
        assert doc_count1 == doc_count2
        
        print(f"Successfully loaded existing vectorstore!")
        
    except Exception as e:
        pytest.fail(f"Failed to load existing vectorstore: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_pipeline_real_ask_question(temp_speech_file, temp_persist_dir, monkeypatch):
    """Test asking a real question through the pipeline."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    monkeypatch.setattr('src.pipeline.SPEECH_FILE', temp_speech_file)
    monkeypatch.setattr('src.pipeline.CHROMA_PERSIST_DIR', temp_persist_dir)
    monkeypatch.setattr('src.pipeline.LLM_MODEL', model_to_use)
    
    try:
        pipeline = AmbedkarGPTRAGPipeline()
        pipeline.initialize()
        
        # Ask a question
        query = "Who was Dr. B.R. Ambedkar?"
        result = pipeline.ask_question(query)
        
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        print(f"\nAnswer:\n{result['result']}")
        print(f"\n{'='*60}")
        print(f"Source documents: {len(result.get('source_documents', []))}")
        
        # Assertions
        assert "result" in result
        assert len(result["result"]) > 0
        
        # Check if answer mentions Ambedkar
        answer_lower = result["result"].lower()
        assert "ambedkar" in answer_lower
        
        print(f"\nQuestion answered successfully!")
        
    except Exception as e:
        pytest.fail(f"Failed to ask question: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_pipeline_real_multiple_questions(temp_speech_file, temp_persist_dir, monkeypatch):
    """Test asking multiple questions through the pipeline."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    monkeypatch.setattr('src.pipeline.SPEECH_FILE', temp_speech_file)
    monkeypatch.setattr('src.pipeline.CHROMA_PERSIST_DIR', temp_persist_dir)
    monkeypatch.setattr('src.pipeline.LLM_MODEL', model_to_use)
    
    try:
        pipeline = AmbedkarGPTRAGPipeline()
        pipeline.initialize()
        
        questions = [
            "What is the Annihilation of Caste?",
            "When did Ambedkar convert to Buddhism?",
            "What was Ambedkar's role in the Indian Constitution?"
        ]
        
        for i, query in enumerate(questions, 1):
            result = pipeline.ask_question(query)
            
            print(f"\n{'='*60}")
            print(f"Question {i}: {query}")
            print(f"{'='*60}")
            print(f"Answer: {result['result'][:300]}...")
            
            assert "result" in result
            assert len(result["result"]) > 0
        
        print(f"\n{'='*60}")
        print(f"Successfully answered {len(questions)} questions!")
        
    except Exception as e:
        pytest.fail(f"Failed multiple questions test: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_pipeline_real_context_specific_query(temp_speech_file, temp_persist_dir, monkeypatch):
    """Test asking a question that requires specific context."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    monkeypatch.setattr('src.pipeline.SPEECH_FILE', temp_speech_file)
    monkeypatch.setattr('src.pipeline.CHROMA_PERSIST_DIR', temp_persist_dir)
    monkeypatch.setattr('src.pipeline.LLM_MODEL', model_to_use)
    
    try:
        pipeline = AmbedkarGPTRAGPipeline()
        pipeline.initialize()
        
        # Ask specific question from the content
        query = "Where did the mass conversion to Buddhism take place?"
        result = pipeline.ask_question(query)
        
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        print(f"\nAnswer:\n{result['result']}")
        print(f"\n{'='*60}")
        
        # Check if answer mentions Nagpur (the correct answer from our content)
        answer_lower = result["result"].lower()
        assert "nagpur" in answer_lower or "october" in answer_lower or "1956" in answer_lower, \
            "Answer should mention specific details from the document"
        
        print(f"\nContext-specific query answered correctly!")
        
    except Exception as e:
        pytest.fail(f"Failed context-specific query: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_pipeline_real_retrieval_verification(temp_speech_file, temp_persist_dir, monkeypatch):
    """Test that pipeline retrieves relevant documents for queries."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    from src.config import LLM_MODEL, RETRIEVE_K
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    monkeypatch.setattr('src.pipeline.SPEECH_FILE', temp_speech_file)
    monkeypatch.setattr('src.pipeline.CHROMA_PERSIST_DIR', temp_persist_dir)
    monkeypatch.setattr('src.pipeline.LLM_MODEL', model_to_use)
    
    try:
        pipeline = AmbedkarGPTRAGPipeline()
        pipeline.initialize()
        
        # Get retriever and test retrieval
        retriever = pipeline.vectorstore.as_retriever(search_kwargs={"k": RETRIEVE_K})
        
        query = "Constitution of India"
        retrieved_docs = retriever.invoke(query)
        
        print(f"\nQuery: {query}")
        print(f"Retrieved {len(retrieved_docs)} documents:")
        
        for i, doc in enumerate(retrieved_docs):
            print(f"\n[{i+1}] {doc.page_content[:200]}...")
        
        # Assertions
        assert len(retrieved_docs) > 0
        assert len(retrieved_docs) <= RETRIEVE_K
        
        # Check if at least one document mentions Constitution
        contents = " ".join([doc.page_content.lower() for doc in retrieved_docs])
        assert "constitution" in contents
        
        print(f"\nRetrieval verification passed!")
        
    except Exception as e:
        pytest.fail(f"Failed retrieval verification: {e}")


@pytest.mark.integration
def test_pipeline_real_text_processing(temp_speech_file, temp_persist_dir, monkeypatch):
    """Test that pipeline correctly processes and chunks the text."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    from src.preprocessing import load_text, split_text
    
    monkeypatch.setattr('src.pipeline.SPEECH_FILE', temp_speech_file)
    monkeypatch.setattr('src.pipeline.CHROMA_PERSIST_DIR', temp_persist_dir)
    
    try:
        # Load and process text manually
        text = load_text(temp_speech_file)
        documents = split_text(text)
        
        print(f"\nLoaded text length: {len(text)} characters")
        print(f"Number of chunks created: {len(documents)}")
        
        assert len(text) > 0
        assert len(documents) > 0
        
        # Show sample chunks
        print(f"\nSample chunks:")
        for i, doc in enumerate(documents[:3]):
            print(f"\n[Chunk {i+1}] Length: {len(doc.page_content)}")
            print(f"{doc.page_content[:150]}...")
        
        # Initialize pipeline
        pipeline = AmbedkarGPTRAGPipeline()
        pipeline.initialize()
        
        # Verify vectorstore has same number of documents
        collection_count = pipeline.vectorstore._collection.count()
        print(f"\nVectorstore document count: {collection_count}")
        
        assert collection_count == len(documents)
        
        print(f"\nText processing verification passed!")
        
    except Exception as e:
        pytest.fail(f"Failed text processing test: {e}")


@pytest.mark.integration
@pytest.mark.skipif(not is_ollama_running(), reason="Ollama is not running")
def test_pipeline_real_end_to_end(temp_speech_file, temp_persist_dir, monkeypatch):
    """Complete end-to-end test of the pipeline."""
    from src.pipeline import AmbedkarGPTRAGPipeline
    from src.config import LLM_MODEL
    
    available_models = get_available_models()
    if not available_models:
        pytest.skip("No Ollama models available")
    
    model_to_use = LLM_MODEL if LLM_MODEL in available_models else available_models[0]
    
    monkeypatch.setattr('src.pipeline.SPEECH_FILE', temp_speech_file)
    monkeypatch.setattr('src.pipeline.CHROMA_PERSIST_DIR', temp_persist_dir)
    monkeypatch.setattr('src.pipeline.LLM_MODEL', model_to_use)
    
    try:
        print(f"\n{'='*60}")
        print(f"END-TO-END PIPELINE TEST")
        print(f"{'='*60}")
        
        # Step 1: Initialize pipeline
        print(f"\nStep 1: Initializing pipeline...")
        pipeline = AmbedkarGPTRAGPipeline()
        pipeline.initialize()
        print(f"✓ Pipeline initialized")
        
        # Step 2: Verify components
        print(f"\nStep 2: Verifying components...")
        assert pipeline.embeddings is not None
        assert pipeline.vectorstore is not None
        assert pipeline.qa_chain is not None
        print(f"✓ All components verified")
        
        # Step 3: Check vectorstore
        print(f"\nStep 3: Checking vectorstore...")
        doc_count = pipeline.vectorstore._collection.count()
        print(f"✓ Vectorstore contains {doc_count} documents")
        assert doc_count > 0
        
        # Step 4: Test retrieval
        print(f"\nStep 4: Testing retrieval...")
        retriever = pipeline.vectorstore.as_retriever(search_kwargs={"k": 3})
        test_docs = retriever.invoke("Ambedkar")
        print(f"✓ Retrieved {len(test_docs)} documents")
        assert len(test_docs) > 0
        
        # Step 5: Ask questions
        print(f"\nStep 5: Asking questions...")
        
        test_questions = [
            "What is the Annihilation of Caste about?",
            "When was Ambedkar born?",
            "What was Ambedkar's contribution to India?"
        ]
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n  Question {i}: {question}")
            result = pipeline.ask_question(question)
            print(f"  Answer length: {len(result['result'])} characters")
            print(f"  Sources used: {len(result.get('source_documents', []))}")
            
            assert len(result['result']) > 0
        
        print(f"\n{'='*60}")
        print(f"✓ END-TO-END TEST PASSED!")
        print(f"{'='*60}")
        
    except Exception as e:
        pytest.fail(f"End-to-end test failed: {e}")


if __name__ == "__main__":
    """Run tests with verbose output."""
    pytest.main([__file__, "-v", "-s"])