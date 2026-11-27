
import hashlib
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from sentence_transformers import CrossEncoder

from src.generation.prompts import get_rag_prompt
from src.generation.llm import get_llm
from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_db import get_vector_store
from src.ingestion.document_loader import load_document
from src.ingestion.text_processor import split_documents
from src.retrieval.retriever import (
    create_bm25_retriever,
    retrieve_hybrid
)


# ----------------------------------
# 1. Answer generation
# ----------------------------------

def generate_answer(retrieved_docs, llm, question: str):

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = get_rag_prompt()

    rag_chain = prompt | llm | StrOutputParser()

    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": answer,
        "sources": retrieved_docs
    }


# ----------------------------------
# 2. Initialize RAG components
# ----------------------------------

def initialize_rag_pipeline(pdf_path):

    # Load and process document for BM25
    document = load_document(pdf_path)

    chunks = split_documents(
        document,
        Path(pdf_path).name
    )

    # Generate document ID
    document_id = hashlib.sha256(
        Path(pdf_path).read_bytes()
    ).hexdigest()

    for chunk in chunks:
        chunk.metadata["document_id"] = document_id

    # Initialize embedding model and vector store
    embedding_model = get_embedding_model()

    vector_store = get_vector_store(
        embedding_model,
        persist_directory="data/advanced_rag_store"
    )

    # Initialize BM25 retriever
    bm25_retriever = create_bm25_retriever(
        chunks,
        k=20
    )

    # Initialize reranker
    reranker = CrossEncoder(
        "BAAI/bge-reranker-base",
        device="cpu"
    )

    # Initialize LLM
    llm = get_llm()

    return {
        "vector_store": vector_store,
        "bm25_retriever": bm25_retriever,
        "reranker": reranker,
        "llm": llm
    }


# ----------------------------------
# 3. Process user question
# ----------------------------------

def answer_question(question, components):

    # Hybrid retrieval
    retrieved_docs = retrieve_hybrid(
        vector_store=components["vector_store"],
        bm25_retriever=components["bm25_retriever"],
        query=question,
        k=20
    )

    # Prepare query-document pairs
    pairs = [
        [question, doc.page_content]
        for doc in retrieved_docs
    ]

    # Rerank retrieved documents
    scores = components["reranker"].predict(pairs)

    ranked_docs = sorted(
        zip(retrieved_docs, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Select top 5 documents
    top_docs = []

    for doc, score in ranked_docs[:5]:
        doc.metadata["reranker_score"] = float(score)
        top_docs.append(doc)

    # Generate final answer
    result = generate_answer(
        retrieved_docs=top_docs,
        llm=components["llm"],
        question=question
    )

    return result
