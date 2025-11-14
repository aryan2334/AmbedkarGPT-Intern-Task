# AmbedkarGPT Intern Task

## Project Overview
AmbedkarGPT is a self-contained Retrieval-Augmented Generation (RAG) assistant that answers questions about Dr. B.R. Ambedkar's speech using only local resources. The system ingests the provided speech, indexes it with ChromaDB, and serves answers through an interactive CLI powered by the Ollama `tinyllama` model so it runs comfortably on low-memory machines.

## How the RAG Pipeline Works
1. `speech.txt` is loaded via LangChain's `TextLoader`.
2. The content is split with `CharacterTextSplitter(chunk_size=500, chunk_overlap=50)`.
3. Each chunk is embedded using the local Hugging Face model `sentence-transformers/all-MiniLM-L6-v2`.
4. Embeddings are stored in a persistent `Chroma` database under `chroma_db/`.
5. At runtime, a retriever pulls the top `k=3` most similar chunks.
6. The retrieved context is fed to an Ollama-hosted `tinyllama` LLM through a LangChain `RetrievalQA` (stuff mode) chain.
7. The CLI loops so you can keep asking questions until you type `exit` or `quit`.

### ASCII Architecture Diagram
```
speech.txt
   │
   ▼
TextLoader → CharacterTextSplitter → HuggingFaceEmbeddings
                                              │
                                              ▼
                                         Chroma DB
                                              │
                                   Retriever (k=3 chunks)
                                              │
                                              ▼
                                   Ollama tinyllama (LLM)
                                              │
                                              ▼
                                       CLI Answers
```

## Setup Instructions

### 1. Install Ollama (required for the local LLM)
```
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull tinyllama
```

### 2. Create and activate a Python environment (recommended)
```
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies
```
pip install -r requirements.txt
```

## Running the CLI
```
python main.py
```
The app will automatically create/update the `chroma_db/` directory on first run.

## Sample Output
![Sample Output](docs/sample-output.png)

The screenshot above shows the CLI successfully launching, retrieving the correct RAG context, producing a grounded answer, displaying the supporting chunks, and exiting cleanly when prompted.

## Example Questions
- "What does Ambedkar say about the authority of the shastras?"
- "How does he compare social reform to gardening?"
- "Why does Ambedkar believe caste cannot be removed without challenging scriptures?"

## Troubleshooting
- **Missing speech.txt**: Ensure the file exists in the project root with the exact provided content.
- **Ollama errors**: Verify that Ollama is running and that `ollama pull tinyllama` completed successfully.
- **Embedding failures**: The first run may download the Hugging Face model; make sure you have disk space and an internet connection for the initial download.
- **Chroma permission issues**: Confirm you have write access to the repository so the `chroma_db/` directory can be created.

## Notes on Local-Only Operation
- The project intentionally avoids OpenAI and other cloud APIs.
- Embeddings are generated with a local Hugging Face model.
- Vector search uses the on-disk Chroma database.
- Generation runs entirely through the local Ollama runtime.

