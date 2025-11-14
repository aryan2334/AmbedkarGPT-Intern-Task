# AmbedkarGPT Intern Task

## Project Overview
AmbedkarGPT is a self-contained Retrieval-Augmented Generation (RAG) assistant that answers questions about Dr. B.R. Ambedkar's speech using only local resources. The system ingests the provided speech, indexes it with ChromaDB, and serves answers through an interactive CLI powered by the Ollama `tinyllama` model so it runs comfortably on low-memory machines.

## Clean Architecture Diagram
```
speech.txt
   │
   ▼
Chunking (CharacterTextSplitter)
   │
   ▼
Embeddings (HuggingFace)
   │
   ▼
Chroma Vector DB
   │
   ▼
Retriever (k = 3)
   │
   ▼
LLM (Ollama tinyllama)
   │
   ▼
Answer surfaced in CLI
```

## How It Works
1. **Load source speech** – LangChain’s `TextLoader` ingests `speech.txt` verbatim so provenance stays transparent.
2. **Split into context windows** – `CharacterTextSplitter` creates overlapping 500-character chunks, preserving continuity between segments.
3. **Generate embeddings** – A local HuggingFace encoder (`sentence-transformers/all-MiniLM-L6-v2`) turns each chunk into a dense vector.
4. **Persist vectors in ChromaDB** – Chroma’s on-disk store keeps embeddings and metadata, enabling instant reuse on future runs.
5. **Retrieve top-k passages** – A similarity search fetches the three most relevant chunks for every question.
6. **Ground the LLM response** – Ollama serves the `tinyllama` model, which receives only the retrieved context plus the user’s question.
7. **Display answer + evidence** – The CLI prints the final response, lists the supporting snippets, and loops until the user types `exit`.

## Tech Stack
- **LangChain** – Orchestration layer for loading, splitting, and retrieval chaining.
- **HuggingFace Embeddings** – Local sentence-transformer for semantic understanding.
- **ChromaDB** – Lightweight persistent vector store.
- **Ollama (tinyllama)** – CPU-friendly local LLM runtime.
- **Python** – Glue language for the entire pipeline.
- **CLI Tooling** – Simple REPL for interactive experimentation.

## Sample CLI Output (Colorized Preview)
```text
? Question: What is the root cause of caste?
✔ Answer: The belief in the sanctity of the shastras is the real enemy. Ambedkar argues that caste survives only while scriptures remain unquestioned, so dismantling that authority is the true remedy.

📄 Source 1: speech.txt -> "So long as people believe in the sanctity of the shastras, they will never be able to get rid of caste..."
📄 Source 2: speech.txt -> "The real remedy is to destroy the belief in the sanctity of the shastras..."

? Question: exit
✔ Answer: Goodbye!
```

## Screenshot: Example RAG Interaction
![Sample Output](docs/sample-output.png)

The screenshot above shows the CLI successfully launching, retrieving the correct RAG context, producing a grounded answer, displaying the supporting chunks, and exiting cleanly when prompted.

## Why This Project Matters
- Demonstrates end-to-end **offline AI** with zero cloud dependencies.
- Highlights a **lightweight RAG architecture** that runs on modest laptops.
- Showcases **local vector search** with persistent Chroma storage.
- Emphasizes **retrieval-grounded responses** for safer answers.
- Proves **resource-efficient LLM execution** using Ollama’s `tinyllama`.

## Future Improvements
- Add a polished **web UI** (FastAPI, Streamlit, or similar).
- Introduce **evaluation metrics** (ROUGE, BLEU, grounding score dashboards).
- Support **multi-document ingestion** with automatic source tagging.
- Implement **model auto-selection** based on hardware and latency targets.
- Provide **Docker packaging** for reproducible deployments.

## Interview-Friendly Highlights
- Clear demonstration of **retrieval-augmented generation** with explainable outputs.
- **Hash-based vector refresh** ensures the database stays aligned with the source text.
- Smooth **CLI UX** that highlights context snippets and safe exit behavior.
- **Tiny footprint**: runs on CPU-only machines without GPU dependencies.
- Easy to extend toward **production-ready RAG services** or research prototypes.

## How the RAG Pipeline Works
1. `speech.txt` is loaded via LangChain's `TextLoader`.
2. The content is split with `CharacterTextSplitter(chunk_size=500, chunk_overlap=50)`.
3. Each chunk is embedded using the local Hugging Face model `sentence-transformers/all-MiniLM-L6-v2`.
4. Embeddings are stored in a persistent `Chroma` database under `chroma_db/`.
5. At runtime, a retriever pulls the top `k=3` most similar chunks.
6. The retrieved context is fed to an Ollama-hosted `tinyllama` LLM through a LangChain `RetrievalQA` (stuff mode) chain.
7. The CLI loops so you can keep asking questions until you type `exit` or `quit`.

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

