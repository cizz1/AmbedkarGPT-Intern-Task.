# AmbedkarGPTRAGPipeline

A RAG-based Q&A CLI application using Python + LangChain + Chroma + Ollama (Mistral 7B).

## Overview

This application allows users to ask questions about B.R. Ambedkar's "The Annihilation of Caste" speech and receive answers based on the content of the speech using Retrieval-Augmented Generation (RAG) techniques.

## Pipeline Visualization

```
┌──────────────────────┐
│    Load Text File    │
│     (speech.txt)     │
└──────────┬───────────┘
           │
┌──────────▼─────────── ┐
│  Split Text into      │
│   Semantic Chunks     │
│ (Recursive Splitter)  │
└──────────┬─────────── ┘
           │
┌──────────▼─────────── ┐
│  Create Embeddings    │
│ (MiniLM-L6-v2 Model)  │
└──────────┬─────────── ┘
           │
┌──────────▼─────────── ┐
│  Store Chunks +       │
│  Embeddings in        │
│   Chroma Vector DB    │
│   (with persistence)  │
└──────────┬─────────── ┘
           │
┌──────────▼────────────── ┐
│  User Asks a Question    │
│      in CLI              │
└──────────┬────────────── ┘
           │
┌──────────▼────────────── ┐
│ Retrieve Top-K Relevant  │
│   Chunks from Chroma     │
│ (Semantic Search)        │
└──────────┬────────────── ┘
           │
┌──────────▼────────────── ┐
│ Build Prompt:            │
│  - System Instructions   │
│  - Retrieved Chunks      │
│  - User Question         │
└──────────┬────────────── ┘
           │
┌──────────▼────────────── ┐
│   Send Prompt to         │
│  Ollama (Mistral 7B)     │
│   for Answer Generation  │
└──────────┬────────────── ┘
           │
┌──────────▼────────────── ┐
│   Generate Final Answer  │
│   using RAG Output       │
└──────────┬────────────── ┘
           │
┌──────────▼────────────── ┐
│ Display Answer in CLI    │
│   (Loop continues)       │
└──────────────────────────┘
```

## Features

- Loads and processes text from `speech.txt`
- Splits text into meaningful chunks
- Creates embeddings using HuggingFace (all-MiniLM-L6-v2)
- Stores embeddings in a local Chroma vector database with persistence
- Retrieves relevant chunks based on user queries
- Uses Ollama (Mistral 7B) to generate answers
- Command-line interface for interactive Q&A
- Optimized to skip tokenization and chunking when embeddings are already available

## Architecture

The application follows a modular RAG architecture with the following components:

1. **Preprocessing Module** (`src/preprocessing.py`): Handles text loading and chunking
2. **Embedder Module** (`src/embedder.py`): Creates embeddings using HuggingFace models
3. **Vector Store Module** (`src/vectorstore.py`): Manages Chroma vector database persistence
4. **QA Chain Module** (`src/qa_chain.py`): Handles the question-answering pipeline with Ollama
5. **Pipeline Module** (`src/pipeline.py`): Orchestrates all components into a cohesive RAG pipeline
6. **Configuration** (`src/config.py`): Centralized configuration management

## Technical Implementation Details

### Configuration Management

All application configuration is centralized in `src/config.py`:
- **File paths**: `SPEECH_FILE`, `CHROMA_PERSIST_DIR`, `CHROMA_COLLECTION_NAME`
- **Model configurations**: `EMBEDDING_MODEL`, `LLM_MODEL`
- **Text processing**: `CHUNK_SIZE`, `CHUNK_OVERLAP`
- **Retrieval parameters**: `RETRIEVE_K`

This approach allows easy modification of parameters without changing code logic.

### Pipeline Composition

The main pipeline is orchestrated in `src/pipeline.py` through the `AmbedkarGPTRAGPipeline` class:
1. **Initialization**: Creates embeddings model and loads/creates vector store
2. **Optimization**: Skips expensive operations when embeddings already exist
3. **QA Chain Creation**: Combines vector store retriever with Ollama LLM
4. **Interactive Loop**: Processes user queries through retrieval and generation

### Chunking Strategy

Text is split using LangChain's `RecursiveCharacterTextSplitter` with:
- **Chunk size**: 300 characters (optimized for document coherence)
- **Overlap**: 50 characters (ensures context continuity between chunks)
- **Separators**: `["\n\n", "\n", ".", " ", ""]` (prioritizes natural breaks)

This strategy balances context preservation with retrieval efficiency, ensuring chunks contain meaningful semantic units while maintaining manageable sizes for embedding and retrieval.

### Retrieval and Generation Process

1. **Document Retrieval**: Top 4 most relevant chunks are retrieved from Chroma vector store
2. **Context Formation**: All 4 retrieved documents are combined into a single context
3. **Prompt Construction**: System prompt + context + user question are formatted
4. **Response Generation**: Full context is sent to Ollama's Mistral 7B model
5. **Answer Delivery**: Generated response is displayed to user

### Prompt Engineering

The system uses a grounded prompt template to ensure factual responses:
```
You are a knowledgeable assistant specializing in Dr. B.R. Ambedkar's "The Annihilation of Caste" speech. 
Use only the provided context chunks to answer questions. Do not make up information or use external knowledge. 
If the context doesn't contain enough information to answer the question, say so. 
Always base your responses strictly on the provided chunks.
```

This grounding technique prevents hallucination by constraining the model to only use information from retrieved documents.

## Optimizations

### Database Persistence
- Uses Chroma's built-in persistence to store embeddings on disk
- On subsequent runs, automatically detects existing embeddings and skips expensive tokenization and chunking
- Significantly reduces startup time on subsequent executions

### Efficient Initialization
- When embeddings exist in the persistence directory, the pipeline skips:
  - Text loading from file
  - Text chunking/splitting
  - Embedding generation
  - Vector store creation
- Directly loads the existing vector store and proceeds to QA chain initialization

## Prerequisites

- Python 3.12
- Ollama with Mistral 7B model
- Virtual environment (recommended)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd AmbedkarGPTRAGPipeline
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Install Ollama from https://ollama.ai and pull the Mistral model:
   ```bash
   ollama pull mistral:7b  #latest version of the model 
   ```

## Usage

Run the application:
```bash
python main.py
```

Enter your questions when prompted. Type 'quit' or 'exit' to exit the application.

On the first run, the application will:
1. Load and process the text from `speech.txt`
2. Split the text into chunks
3. Generate embeddings using the HuggingFace model
4. Store embeddings in the Chroma vector database
5. Initialize the QA chain

On subsequent runs, if embeddings are found in the persistence directory, the application will:
1. Skip text loading, chunking, and embedding generation
2. Directly load the existing vector store
3. Initialize the QA chain
4. Start the interactive CLI

## Project Structure

```
AmbedkarGPTRAGPipeline/
├── main.py              # Main entry point
├── speech.txt           # Source text document
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── embeddings/          # Chroma persistence directory (created on first run)
├── src/                 # Source code modules
│   ├── config.py        # Configuration constants
│   ├── preprocessing.py # Text loading and splitting
│   ├── embedder.py      # Embedding creation
│   ├── vectorstore.py   # Vector store management
│   ├── qa_chain.py      # Question-answering chain
│   └── pipeline.py      # Main RAG pipeline
└── tests/               # Unit tests
    ├── test_preprocessing.py
    ├── test_embedder.py
    ├── test_vectorstore.py
    ├── test_qa_chain.py
    ├── test_ollama.py
    └── test_pipeline.py
```

## How It Works

1. **First Run**:
   - The application loads the text from `speech.txt`
   - The text is split into chunks using LangChain's text splitter
   - Embeddings are created using HuggingFace's all-MiniLM-L6-v2 model
   - The embeddings are stored in a Chroma vector database in the `embeddings/` directory
   - The QA chain is initialized with Ollama's Mistral 7B model

2. **Subsequent Runs**:
   - The application detects existing embeddings in the `embeddings/` directory
   - Skips text loading, chunking, and embedding generation
   - Directly loads the existing vector store
   - Initializes the QA chain
   - Starts the interactive CLI

3. **During Q&A**:
   - When a user asks a question:
     - Relevant chunks are retrieved from the vector store
     - The question and relevant context are sent to Ollama's Mistral 7B model
     - The model generates an answer based on the context
     - The answer is displayed to the user

## Development

To run tests:
```bash
python -m pytest tests/
```

## License

MIT License