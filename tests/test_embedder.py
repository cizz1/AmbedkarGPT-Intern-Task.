"""
Unit and integration tests for embedder module.
"""

import os
import sys
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))



@patch('src.embedder.HuggingFaceEmbeddings')
def test_create_embeddings(mock_embeddings):
    """Test embeddings creation with custom model."""
    from src.embedder import create_embeddings
    
    mock_instance = MagicMock()
    mock_embeddings.return_value = mock_instance
    
    embeddings = create_embeddings("test-model")
    
    mock_embeddings.assert_called_once_with(model_name="test-model")
    assert embeddings == mock_instance


@patch('src.embedder.HuggingFaceEmbeddings')
def test_create_embeddings_default_model(mock_embeddings):
    """Test embeddings creation with default model."""
    from src.embedder import create_embeddings
    from src.config import EMBEDDING_MODEL
    
    mock_instance = MagicMock()
    mock_embeddings.return_value = mock_instance
    
    embeddings = create_embeddings()
    
    mock_embeddings.assert_called_once_with(model_name=EMBEDDING_MODEL)
    assert embeddings == mock_instance


@patch('src.embedder.HuggingFaceEmbeddings')
def test_create_embeddings_error_handling(mock_embeddings):
    """Test embeddings creation error handling."""
    from src.embedder import create_embeddings
    
    mock_embeddings.side_effect = Exception("Model download failed")
    
    with pytest.raises(Exception, match="Model download failed"):
        create_embeddings("invalid-model")
    
    mock_embeddings.assert_called_once_with(model_name="invalid-model")



@pytest.mark.integration
def test_embeddings_real_initialization():
    """Test real embeddings initialization with actual model."""
    from src.embedder import create_embeddings
    from src.config import EMBEDDING_MODEL
    
    try:
        embeddings = create_embeddings()
        
        from langchain_huggingface import HuggingFaceEmbeddings
        assert isinstance(embeddings, HuggingFaceEmbeddings)
        
        assert embeddings.model_name == EMBEDDING_MODEL
        
        print(f"\nSuccessfully loaded model: {EMBEDDING_MODEL}")
        
    except Exception as e:
        pytest.fail(f"Failed to initialize real embeddings: {e}")


@pytest.mark.integration
def test_embeddings_single_text():
    """Test embedding a single text string."""
    from src.embedder import create_embeddings
    
    embeddings = create_embeddings()
    
    text = "Dr. B.R. Ambedkar was a great social reformer."
    
    try:
        embedding_vector = embeddings.embed_query(text)
        
        print(f"\nText: {text}")
        print(f"Embedding dimension: {len(embedding_vector)}")
        print(f"First 5 values: {embedding_vector[:5]}")
        
        assert isinstance(embedding_vector, list)
        assert len(embedding_vector) > 0
        assert all(isinstance(x, float) for x in embedding_vector)
        
        assert len(embedding_vector) in [384, 768, 1024], \
            f"Unexpected embedding dimension: {len(embedding_vector)}"
        
    except Exception as e:
        pytest.fail(f"Failed to embed text: {e}")


@pytest.mark.integration
def test_embeddings_multiple_texts():
    """Test embedding multiple texts (batch processing)."""
    from src.embedder import create_embeddings
    
    embeddings = create_embeddings()
    
    texts = [
        "Dr. Ambedkar fought for social justice.",
        "The Annihilation of Caste is his famous speech.",
        "He was the architect of the Indian Constitution."
    ]
    
    try:
        embedding_vectors = embeddings.embed_documents(texts)
        
        print(f"\nEmbedded {len(texts)} texts")
        print(f"Embedding dimension: {len(embedding_vectors[0])}")
        
        assert isinstance(embedding_vectors, list)
        assert len(embedding_vectors) == len(texts)
        
        for i, vec in enumerate(embedding_vectors):
            assert isinstance(vec, list)
            assert len(vec) > 0
            assert all(isinstance(x, float) for x in vec)
            print(f"Text {i+1} embedding length: {len(vec)}")
        
        dimensions = [len(vec) for vec in embedding_vectors]
        assert len(set(dimensions)) == 1, "Embeddings have different dimensions"
        
    except Exception as e:
        pytest.fail(f"Failed to embed multiple texts: {e}")


@pytest.mark.integration
def test_embeddings_similarity():
    """Test that similar texts have similar embeddings (cosine similarity)."""
    from src.embedder import create_embeddings
    
    embeddings = create_embeddings()
    
    text1 = "Dr. Ambedkar was a social reformer."
    text2 = "Ambedkar fought for social justice and equality."
    text3 = "The weather is sunny today."
    
    try:
        vec1 = np.array(embeddings.embed_query(text1))
        vec2 = np.array(embeddings.embed_query(text2))
        vec3 = np.array(embeddings.embed_query(text3))
        
        def cosine_similarity(v1, v2):
            return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        
        sim_1_2 = cosine_similarity(vec1, vec2)
        sim_1_3 = cosine_similarity(vec1, vec3)
        
        print(f"\nText 1: {text1}")
        print(f"Text 2: {text2}")
        print(f"Text 3: {text3}")
        print(f"\nSimilarity (1-2): {sim_1_2:.4f}")
        print(f"Similarity (1-3): {sim_1_3:.4f}")
        
        assert sim_1_2 > sim_1_3, \
            f"Expected similar texts to have higher similarity: {sim_1_2} vs {sim_1_3}"
        
        assert sim_1_2 > 0.5, f"Similarity too low for related texts: {sim_1_2}"
        
    except Exception as e:
        pytest.fail(f"Failed to test similarity: {e}")


@pytest.mark.integration
def test_embeddings_ambedkar_specific():
    """Test embeddings with Ambedkar-specific content."""
    from src.embedder import create_embeddings
    
    embeddings = create_embeddings()
    
    texts = [
        "The Annihilation of Caste is a speech by Dr. B.R. Ambedkar.",
        "Ambedkar advocated for the rights of Dalits and untouchables.",
        "He was the chairman of the drafting committee of the Indian Constitution.",
        "Ambedkar converted to Buddhism along with many followers."
    ]
    
    try:
        embedding_vectors = embeddings.embed_documents(texts)
        
        print(f"\nEmbedded {len(texts)} Ambedkar-related texts")
        
        vectors = [np.array(vec) for vec in embedding_vectors]
        
        def cosine_similarity(v1, v2):
            return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        
        print("\nPairwise similarities:")
        for i in range(len(vectors)):
            for j in range(i+1, len(vectors)):
                sim = cosine_similarity(vectors[i], vectors[j])
                print(f"Text {i+1} <-> Text {j+1}: {sim:.4f}")
        
        for i in range(len(vectors)):
            for j in range(i+1, len(vectors)):
                sim = cosine_similarity(vectors[i], vectors[j])
                assert sim > 0.3, \
                    f"Related texts have too low similarity: {sim} (texts {i+1} and {j+1})"
        
    except Exception as e:
        pytest.fail(f"Failed to test Ambedkar-specific embeddings: {e}")


@pytest.mark.integration
def test_embeddings_empty_text():
    """Test embedding empty or very short text."""
    from src.embedder import create_embeddings
    
    embeddings = create_embeddings()
    
    try:
        embedding_vector = embeddings.embed_query("")
        assert isinstance(embedding_vector, list)
        assert len(embedding_vector) > 0
        print(f"\nEmpty string embedding dimension: {len(embedding_vector)}")
    except Exception as e:
        print(f"\nEmpty string handled with: {e}")
    
    try:
        short_text = "A"
        embedding_vector = embeddings.embed_query(short_text)
        assert isinstance(embedding_vector, list)
        assert len(embedding_vector) > 0
        print(f"Short text '{short_text}' embedding dimension: {len(embedding_vector)}")
    except Exception as e:
        pytest.fail(f"Failed to embed short text: {e}")


@pytest.mark.integration
def test_embeddings_long_text():
    """Test embedding long text (test token limits)."""
    from src.embedder import create_embeddings
    
    embeddings = create_embeddings()
    
    long_text = " ".join([
        "Dr. B.R. Ambedkar was a visionary leader and social reformer.",
        "His speech 'The Annihilation of Caste' is a powerful critique of the caste system.",
        "He believed in equality, justice, and human rights for all.",
        "Ambedkar's work continues to inspire movements for social justice worldwide."
    ] * 20)
    
    try:
        embedding_vector = embeddings.embed_query(long_text)
        
        print(f"\nLong text length: {len(long_text)} characters")
        print(f"Embedding dimension: {len(embedding_vector)}")
        
        assert isinstance(embedding_vector, list)
        assert len(embedding_vector) > 0
        assert all(isinstance(x, float) for x in embedding_vector)
        
    except Exception as e:
        print(f"\nLong text embedding note: {e}")


@pytest.mark.integration
def test_embeddings_consistency():
    """Test that the same text produces the same embedding (deterministic)."""
    from src.embedder import create_embeddings
    
    embeddings = create_embeddings()
    
    text = "Dr. Ambedkar was the architect of the Indian Constitution."
    
    try:
        vec1 = embeddings.embed_query(text)
        vec2 = embeddings.embed_query(text)
        
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)
        
        assert np.allclose(vec1_np, vec2_np, rtol=1e-5), \
            "Same text should produce identical embeddings"
        
        print(f"\nConsistency check passed: embeddings are deterministic")
        
    except Exception as e:
        pytest.fail(f"Failed consistency test: {e}")


@pytest.mark.integration
def test_embeddings_performance():
    """Test embedding generation performance."""
    from src.embedder import create_embeddings
    import time
    
    embeddings = create_embeddings()
    
    texts = [f"Test text number {i} about Dr. Ambedkar's work." for i in range(10)]
    
    try:
        start_time = time.time()
        embedding_vectors = embeddings.embed_documents(texts)
        end_time = time.time()
        
        elapsed_time = end_time - start_time
        avg_time = elapsed_time / len(texts)
        
        print(f"\nEmbedded {len(texts)} texts in {elapsed_time:.4f} seconds")
        print(f"Average time per text: {avg_time:.4f} seconds")
        
        assert elapsed_time < 30, f"Embedding took too long: {elapsed_time} seconds"
        
    except Exception as e:
        pytest.fail(f"Failed performance test: {e}")


if __name__ == "__main__":
    """Run tests with verbose output."""
    pytest.main([__file__, "-v", "-s", "-m", "integration"])