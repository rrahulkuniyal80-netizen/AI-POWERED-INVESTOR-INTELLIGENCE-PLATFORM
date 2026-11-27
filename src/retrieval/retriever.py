

import re
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def create_bm25_retriever(chunks, k=5):
    return BM25Retriever.from_documents(
        documents=chunks,
        preprocess_func=preprocess_text,
        k=k
    )



def reciprocal_rank_fusion(result_lists, rank_constant=60):

    fused_scores = {}
    documents_by_key = {}

    for results in result_lists:

        for rank, doc in enumerate(results, start=1):

            key = (
                doc.metadata.get("document_id"),
                doc.metadata.get("chunk_index")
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
        documents_by_key[key]
        for key in ranked_keys
    ]



def retrieve_hybrid(vector_store, bm25_retriever, query, k=5):
    vector_results = vector_store.similarity_search(
        query=query,
        k=k
    )

    bm25_results = bm25_retriever.invoke(query)

    return reciprocal_rank_fusion([
        vector_results,
        bm25_results
    ])[:k]


def retrieve_hybrid_multi_query(
    vector_store,
    bm25_retriever,
    queries,
    k=20
):
    all_result_lists = []

    for query in queries:
        vector_results = vector_store.similarity_search(
            query=query,
            k=k
        )

        bm25_results = bm25_retriever.invoke(query)

        all_result_lists.extend([
            vector_results,
            bm25_results
        ])

    return reciprocal_rank_fusion(all_result_lists)[:k]



def decompose_query(question, llm):

    prompt = ChatPromptTemplate.from_template("""
    You are a query decomposition assistant.

    Break the user's question into independent,
    focused search queries.

    Rules:
    - Identify every company or entity mentioned.
    - Create focused queries for each independent information requirement.
    - Preserve the year and financial metric.
    - If only one entity is mentioned, return one query.
    - Return only the queries, one per line.
    - Do not answer the question.
    - Do not include introductory text or numbering.

    User question:
    {question}
    """)

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({"question": question})

    queries = [
        re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        for line in response.splitlines()
        if line.strip()
    ]

    return queries or [question]
