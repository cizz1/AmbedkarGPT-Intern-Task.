"""
Unit tests for preprocessing module.
"""

import os
import sys
import tempfile
import pytest
from unittest.mock import patch, mock_open

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.preprocessing import load_text, split_text


def test_load_text_success():
    """Test successful text loading from file."""
    # Create a temporary file with test content
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        f.write("This is a test file.\nWith multiple lines.")
        temp_filename = f.name
    
    try:
        # Test loading text
        content = load_text(temp_filename)
        assert content == "This is a test file.\nWith multiple lines."
    finally:
        # Clean up
        os.unlink(temp_filename)


def test_load_text_file_not_found():
    """Test loading text from non-existent file."""
    with pytest.raises(FileNotFoundError):
        load_text("non_existent_file.txt")


def test_split_text():
    """Test text splitting functionality."""
    text = "This is a sample text. " * 100  # Create a long text
    documents = split_text(text, chunk_size=50, chunk_overlap=10)
    
    assert isinstance(documents, list)
    assert len(documents) > 0
    # Check that documents are not empty and are of the correct type
    assert all(hasattr(doc, 'page_content') for doc in documents)
    assert all(len(doc.page_content) > 0 for doc in documents)