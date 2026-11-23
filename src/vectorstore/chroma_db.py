from langchain_chroma import Chroma


def get_vector_store(embedding_model, persist_directory="data/vector_store"):

    vector_store = Chroma(
        collection_name="investor_documents",
        embedding_function=embedding_model,
        persist_directory=persist_directory
    )

    return vector_store

def get_collection_count(vector_store):
    return vector_store._collection.count()