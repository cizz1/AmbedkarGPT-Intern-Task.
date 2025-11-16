"""
Configuration module for AmbedkarGPT.
Contains all the configuration constants used throughout the application.
"""

SPEECH_FILE = "speech.txt"
CHROMA_PERSIST_DIR = "embeddings"
CHROMA_COLLECTION_NAME = "ambedkar_speech"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "mistral:7b"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

RETRIEVE_K = 4