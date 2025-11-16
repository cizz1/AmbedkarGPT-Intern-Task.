from unittest.mock import patch, MagicMock
import pytest

@patch('src.vectorstore.os.path.exists')
@patch('src.vectorstore.os.listdir')
@patch('src.vectorstore.Chroma')
def test_create_vectorstore(mock_chroma, mock_listdir, mock_exists):
    """Test vectorstore creation when no existing store exists."""
    # Import here to ensure patches are active
    from src.vectorstore import create_vectorstore
    
    # Mock os.path.exists to return False (no existing vectorstore)
    mock_exists.return_value = False
    
    # Mock the Chroma.from_documents return value
    mock_instance = MagicMock()
    mock_chroma.from_documents.return_value = mock_instance
    
    # Create mock documents and embeddings
    mock_documents = [MagicMock()]
    mock_embeddings = MagicMock()
    
    # Call the function
    vectorstore = create_vectorstore(mock_documents, mock_embeddings)
    
    # Assertions
    mock_chroma.from_documents.assert_called_once_with(
        documents=mock_documents,
        embedding=mock_embeddings,
        persist_directory='embeddings',
        collection_name='ambedkar_speech'
    )
    
    # Verify the return value
    assert vectorstore == mock_instance


@patch('src.vectorstore.os.path.exists')
@patch('src.vectorstore.os.listdir')
@patch('src.vectorstore.Chroma')
def test_create_vectorstore_loads_existing(mock_chroma, mock_listdir, mock_exists):
    """Test vectorstore loading when existing store exists."""
    from src.vectorstore import create_vectorstore
    
    # Mock os.path.exists to return True (existing vectorstore)
    mock_exists.return_value = True
    mock_listdir.return_value = ['some_file']  # Directory not empty
    
    # Mock the Chroma constructor (not from_documents)
    mock_instance = MagicMock()
    mock_chroma.return_value = mock_instance
    
    # Create mock documents and embeddings
    mock_documents = [MagicMock()]
    mock_embeddings = MagicMock()
    
    # Call the function
    vectorstore = create_vectorstore(mock_documents, mock_embeddings)
    
    # Assertions - should call Chroma constructor, not from_documents
    mock_chroma.assert_called_once_with(
        persist_directory='embeddings',
        collection_name='ambedkar_speech',
        embedding_function=mock_embeddings
    )
    
    # Should NOT call from_documents
    mock_chroma.from_documents.assert_not_called()
    
    # Verify the return value
    assert vectorstore == mock_instance


@patch('src.vectorstore.os.path.exists')
@patch('src.vectorstore.os.listdir')
@patch('src.vectorstore.Chroma')
def test_create_vectorstore_no_documents_no_existing(mock_chroma, mock_listdir, mock_exists):
    """Test vectorstore creation fails when no documents and no existing store."""
    from src.vectorstore import create_vectorstore
    
    # Mock os.path.exists to return False (no existing vectorstore)
    mock_exists.return_value = False
    
    # Create mock embeddings but NO documents
    mock_embeddings = MagicMock()
    
    # Should raise ValueError
    with pytest.raises(ValueError, match="No existing vectorstore found and no documents provided"):
        create_vectorstore([], mock_embeddings)