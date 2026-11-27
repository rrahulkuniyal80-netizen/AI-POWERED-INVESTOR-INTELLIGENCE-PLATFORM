import hashlib
from pathlib import Path
from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_db import get_vector_store
from src.ingestion.document_loader import load_document
from src.ingestion.text_processor import split_documents
from src.retrieval.retriever import (
    create_bm25_retriever,
    retrieve_hybrid
)

from sentence_transformers import CrossEncoder

# 1. Load Apple document and generate chunks for BM25
pdf_path = "data/raw_pdfs/2024_Apple.pdf"

document = load_document(pdf_path)
chunks = split_documents(document, "2024_Apple.pdf")

document_id = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()
for chunk in chunks:
    chunk.metadata["document_id"] = document_id


# 2. Initialize dense retriever
embedding_model = get_embedding_model()

vector_store = get_vector_store(
    embedding_model,
    persist_directory="data/advanced_rag_store"
)

# 3. Initialize BM25 retriever
bm25_retriever = create_bm25_retriever(chunks, k=20)


# 4. Perform hybrid retrieval
query = "What was Apple's net income for the fiscal year ended September 28, 2024?"



retrieved_chunks = retrieve_hybrid(
    vector_store=vector_store,
    bm25_retriever=bm25_retriever,
    query=query,
    k=20
)

pairs = [
    [query, chunk.page_content]
    for chunk in retrieved_chunks
]
reranker = CrossEncoder("BAAI/bge-reranker-base")
scores = reranker.predict(pairs)

ranked_chunks = sorted(
    zip(retrieved_chunks, scores),
    key=lambda x: x[1],
    reverse=True
)

top_chunks = [chunk for chunk, score in ranked_chunks[:5]]

for rank, (chunk, score) in enumerate(ranked_chunks[:10], start=1):

    print(f"\n{'=' * 60}")
    print("Rank:", rank)
    print("Score:", round(float(score), 4))
    print("Chunk index:", chunk.metadata.get("chunk_index"))
    print("Page:", chunk.metadata.get("page_numbers"))
    print("Content:", chunk.page_content[:500])




