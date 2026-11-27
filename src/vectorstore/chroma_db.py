from langchain_chroma import Chroma


def get_vector_store(embedding_model, persist_directory="data/advanced_rag_store"):

    vector_store = Chroma(
        collection_name="advanced_investor_documents",
        embedding_function=embedding_model,
        persist_directory=persist_directory
    )

    return vector_store

def get_collection_count(vector_store):
    return vector_store._collection.count()