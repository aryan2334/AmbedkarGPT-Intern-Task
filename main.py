"""
AmbedkarGPT Intern Task - RAG CLI Application.

This script loads Dr. B.R. Ambedkar's speech, indexes it with Chroma, and
offers a Retrieval-Augmented Generation chat loop powered by a local Ollama LLM.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path
from typing import List

from langchain.chains import RetrievalQA
from langchain.document_loaders import TextLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import Ollama
from langchain.schema import Document
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma

BASE_DIR = Path(__file__).parent
SPEECH_PATH = BASE_DIR / "speech.txt"
CHROMA_DIR = BASE_DIR / "chroma_db"
HASH_PATH = CHROMA_DIR / ".speech.hash"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "tinyllama"
COLLECTION_NAME = "ambedkar_speech"


def ensure_speech_file(path: Path) -> None:
    """Verify that the source speech file exists and is readable."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required speech file not found at {path}. "
            "Re-create speech.txt before running the assistant."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Expected {path} to be a file, but found something else.")
    if path.stat().st_size == 0:
        raise ValueError("speech.txt is empty. Populate it with the required speech text.")


def load_documents(path: Path) -> List[Document]:
    """Load raw text into LangChain Document objects."""
    try:
        loader = TextLoader(str(path), encoding="utf-8")
        return loader.load()
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError(f"Unable to load speech from {path}: {exc}") from exc


def split_documents(documents: List[Document]) -> List[Document]:
    """Break the speech into overlapping chunks for retrieval."""
    if not documents:
        raise ValueError("No documents were loaded for splitting.")

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)


def build_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """Instantiate the local HuggingFace embedding model."""
    try:
        return HuggingFaceEmbeddings(model_name=model_name)
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError(
            "Failed to initialize HuggingFace embeddings. "
            "Ensure the model weights are available locally."
        ) from exc


def compute_file_hash(path: Path) -> str:
    """Compute a SHA-256 digest of the speech file so we can detect changes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4096), b""):
            digest.update(chunk)
    return digest.hexdigest()


def should_rebuild_vectorstore(current_hash: str) -> bool:
    """Determine whether the persisted Chroma DB should be refreshed."""
    try:
        if not HASH_PATH.exists():
            return True
        saved_hash = HASH_PATH.read_text(encoding="utf-8").strip()
        return saved_hash != current_hash
    except OSError as exc:  # pragma: no cover - defensive
        raise RuntimeError(f"Unable to read hash file at {HASH_PATH}: {exc}") from exc


def persist_hash(hash_value: str) -> None:
    """Persist the current speech hash alongside the Chroma database."""
    try:
        HASH_PATH.write_text(hash_value, encoding="utf-8")
    except OSError as exc:  # pragma: no cover - defensive
        raise RuntimeError(f"Unable to write hash metadata to {HASH_PATH}: {exc}") from exc


def prepare_chroma_dir(directory: Path, rebuild: bool) -> None:
    """Ensure the Chroma directory exists and is writable."""
    try:
        if rebuild and directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"Unable to prepare vector database directory at {directory}: {exc}"
        ) from exc


def vectorstore_is_empty(vectorstore: Chroma) -> bool:
    """Heuristic check to see whether the Chroma collection has stored embeddings."""
    try:
        return vectorstore._collection.count() == 0  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover - chroma internals
        # If the check fails, assume the store already contains data.
        return False


def initialize_vectorstore(chunks: List[Document], embeddings: HuggingFaceEmbeddings) -> Chroma:
    """Create (or reuse) a persisted Chroma database backed by local embeddings."""
    speech_hash = compute_file_hash(SPEECH_PATH)
    rebuild = should_rebuild_vectorstore(speech_hash)
    prepare_chroma_dir(CHROMA_DIR, rebuild)

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    if rebuild or vectorstore_is_empty(vectorstore):
        vectorstore.add_documents(chunks)
        vectorstore.persist()
        persist_hash(speech_hash)

    return vectorstore


def initialize_llm(model_name: str) -> Ollama:
    """Initialize the local Ollama-backed LLM."""
    try:
        # `num_gpu=0` forces CPU inference, which is safer on smaller devices.
        # Users with enough VRAM can remove this constraint for higher throughput.
        return Ollama(model=model_name, num_gpu=0)
    except Exception as exc:  # pragma: no cover - environment specific
        raise RuntimeError(
            "Failed to start the Ollama client. "
            "Install Ollama and ensure the requested model is pulled."
        ) from exc


def build_qa_chain(vectorstore: Chroma, llm: Ollama) -> RetrievalQA:
    """Assemble the RetrievalQA chain using the 'stuff' strategy."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )


def interactive_cli(qa_chain: RetrievalQA) -> None:
    """Run a simple REPL so users can keep asking questions."""
    print("\nAmbedkarGPT RAG CLI")
    print("Ask about the speech. Type 'exit' or 'quit' to stop.")

    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break

        if not question:
            print("Please enter a question or 'exit' to leave.")
            continue

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            result = qa_chain.invoke({"query": question})
        except Exception as exc:  # pragma: no cover - runtime guard
            print(f"[error] Unable to generate an answer: {exc}")
            continue

        answer = result.get("result", "").strip()
        sources = result.get("source_documents", [])

        print("\nAnswer:\n")
        print(answer or "(No answer returned)")

        if sources:
            print("\nRetrieved context:")
            for idx, doc in enumerate(sources, start=1):
                snippet = doc.page_content.replace("\n", " ")
                snippet = (snippet[:197] + "...") if len(snippet) > 200 else snippet
                source_label = doc.metadata.get("source", "speech.txt")
                print(f"  {idx}. {source_label} -> {snippet}")


def main() -> None:
    """Orchestrate the complete RAG pipeline."""
    try:
        ensure_speech_file(SPEECH_PATH)
        documents = load_documents(SPEECH_PATH)
        chunks = split_documents(documents)
        embeddings = build_embeddings(EMBEDDING_MODEL)
        vectorstore = initialize_vectorstore(chunks, embeddings)
        llm = initialize_llm(OLLAMA_MODEL)
        qa_chain = build_qa_chain(vectorstore, llm)
    except Exception as exc:
        print(f"[fatal] {exc}")
        sys.exit(1)

    interactive_cli(qa_chain)


if __name__ == "__main__":
    main()

