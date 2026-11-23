from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_db import get_vector_store

embedding_model = get_embedding_model()
vector_store = get_vector_store(embedding_model)

# Check total stored records
print("Total stored chunks:", vector_store._collection.count())

# Retrieve stored records
data = vector_store.get(
    include=["documents", "metadatas"],
    limit=5
)

for i, (document, metadata) in enumerate(
    zip(data["documents"], data["metadatas"]), start=1
):
    print(f"\n---------- CHUNK {i} ----------")
    print("Content:", document[:300])
    print("Metadata:", metadata)