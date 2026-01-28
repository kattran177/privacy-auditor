from __future__ import annotations

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = os.path.join(os.getcwd(), ".chroma")
COLLECTION_NAME = "document_vault"


def _ensure_chroma_dir() -> None:
    """Ensure ChromaDB directory exists."""
    os.makedirs(CHROMA_DIR, exist_ok=True)


def load_pdf_documents(file_path: str):
    """
    Load and extract pages from a PDF file using PyPDFLoader with error handling.

    Args:
        file_path: Path to the PDF file
        
    Returns:
        List of document objects
        
    Raises:
        ValueError: if the PDF is empty, password-protected, or unreadable
    """
    if not os.path.exists(file_path):
        raise ValueError(f"File not found: {file_path}")
        
    try:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
    except Exception as e:
        # Handle encrypted/password-protected PDFs
        if "password" in str(e).lower() or "encrypted" in str(e).lower():
            raise ValueError("PDF is password-protected. Please provide an unlocked version.") from e
        raise ValueError(f"Failed to load PDF: {str(e)}") from e

    if not docs:
        raise ValueError("PDF contains no pages.")
        
    # Check if all pages are empty
    total_text = "".join((doc.page_content or "").strip() for doc in docs)
    if not total_text:
        raise ValueError("PDF appears to have no extractable text content.")

    return docs


def split_documents(docs, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Split documents into chunks with specified size and overlap.
    
    Args:
        docs: List of document objects
        chunk_size: Maximum characters per chunk
        chunk_overlap: Character overlap between chunks
        
    Returns:
        List of document chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_documents(docs)


def build_vector_store(docs) -> Chroma:
    """
    Create or update a persistent Chroma collection using OllamaEmbeddings.
    
    Args:
        docs: List of document chunks to add
        
    Returns:
        Chroma vector store instance
    """
    _ensure_chroma_dir()

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434"
    )

    try:
        # Try to load existing collection
        vectordb = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )
        
        # Add new documents if provided
        if docs:
            vectordb.add_documents(docs)
            
        return vectordb
        
    except Exception:
        # Create new collection if loading fails
        if not docs:
            raise ValueError("Cannot create new collection without documents")
            
        vectordb = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DIR,
        )
        return vectordb


def process_pdf_to_chroma(file_path: str) -> int:
    """
    Complete pipeline: load PDF -> split into chunks -> embed -> store in Chroma.

    Args:
        file_path: Path to the PDF file
        
    Returns:
        Number of chunks successfully stored
        
    Raises:
        ValueError: For PDF processing errors
        RuntimeError: For embedding/storage errors
    """
    try:
        # Load and validate PDF
        docs = load_pdf_documents(file_path)
        
        # Split into chunks
        chunks = split_documents(docs)
        
        if not chunks:
            raise ValueError("No text chunks could be extracted from the PDF")
        
        # Build/update vector store
        vectordb = build_vector_store(chunks)
        
        return len(chunks)
        
    except ValueError:
        # Re-raise PDF processing errors
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to process PDF to ChromaDB: {str(e)}") from e
