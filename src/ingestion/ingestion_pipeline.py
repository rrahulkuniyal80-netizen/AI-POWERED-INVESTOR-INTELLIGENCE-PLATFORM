
import hashlib
from pathlib import Path

from src.ingestion.document_loader import load_document
from src.ingestion.text_processor import split_documents
from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_db import get_vector_store


def ingest_document(file_path):

    # 1. Generate a unique ID for the PDF content
    file_content = Path(file_path).read_bytes()
    document_id = hashlib.sha256(file_content).hexdigest()

    # 2. Load and split the document
    documents = load_document(file_path)
    chunks = split_documents(documents)

    # 3. Add document identity to chunk metadata
    for chunk in chunks:
        chunk.metadata["document_id"] = document_id

    # 4. Initialize embedding model and vector store
    embedding_model = get_embedding_model()
    vector_store = get_vector_store(
        embedding_model,
        persist_directory="data/app_vector_store"
    )

    # 5. Generate deterministic IDs for chunks
    chunk_ids = [
        f"{document_id}_{i}"
        for i in range(len(chunks))
    ]

    # 6. Store chunks
    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    print("Chunks processed:", len(chunks))
    print("Total chunks in database:", vector_store._collection.count())

    return len(chunks)
