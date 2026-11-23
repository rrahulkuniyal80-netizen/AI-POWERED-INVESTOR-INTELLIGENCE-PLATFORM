
import re
from pathlib import Path
from langchain_community.retrievers import BM25Retriever

from src.ingestion.document_loader import load_document
from src.ingestion.text_processor import split_documents
from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_db import get_vector_store
from src.generation.llm import get_llm
from src.generation.rag_pipeline import generate_answer


# 1. Text preprocessing for BM25
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


# 2. Load and split documents
uploaded_documents = []

for pdf_path in Path("data/uploads").glob("*.pdf"):
    documents = load_document(str(pdf_path))
    chunks = split_documents(documents)
    uploaded_documents.extend(chunks)

print("Total uploaded chunks:", len(uploaded_documents))



# 3. Initialize vector search
embedding_model = get_embedding_model()
vector_store = get_vector_store(
    embedding_model,
    persist_directory="data/app_vector_store"
)


# 4. Initialize BM25 search
bm25_retriever = BM25Retriever.from_documents(
    documents=uploaded_documents,
    preprocess_func=preprocess_text,
    k=5
)


# 5. User query
query = query = query = "What was Tesla's total revenue in 2024?"


# 6. Retrieve using both methods
vector_results = vector_store.similarity_search(
    query=query,
    k=5
)

bm25_results = bm25_retriever.invoke(query)


# 7. Reciprocal Rank Fusion
def reciprocal_rank_fusion(result_lists, rank_constant=60):

    fused_scores = {}
    documents_by_key = {}

    for results in result_lists:

        for rank, doc in enumerate(results, start=1):

            key = (
                doc.page_content,
                doc.metadata.get("page_label")
            )

            if key not in fused_scores:
                fused_scores[key] = 0
                documents_by_key[key] = doc

            fused_scores[key] += 1 / (rank_constant + rank)

    ranked_keys = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    return [
        (documents_by_key[key], fused_scores[key])
        for key in ranked_keys
    ]


# 8. Combine retrieval results
hybrid_results = reciprocal_rank_fusion([
    vector_results,
    bm25_results
])

retrieved_docs = [
    doc for doc, score in hybrid_results[:5]
]


# 9. Initialize Groq LLM
llm = get_llm()


# 10. Generate answer using hybrid results
response = generate_answer(
    retrieved_docs=retrieved_docs,
    llm=llm,
    question=query
)


# 11. Display answer
print("\n========== GENERATED ANSWER ==========")
print(response["answer"])


# 12. Display source documents
print("\n========== SOURCES ==========")

for i, doc in enumerate(response["sources"], start=1):

    source = doc.metadata.get("source", "Unknown document")
    page = doc.metadata.get("page_label", "Unknown page")

    document_name = source.split("/")[-1].split("\\")[-1]

    print(f"\n[Source {i}]")
    print(f"Document: {document_name}")
    print(f"Page: {page}")