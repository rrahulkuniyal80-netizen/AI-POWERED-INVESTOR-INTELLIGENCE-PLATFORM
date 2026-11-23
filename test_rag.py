from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_db import get_vector_store
from src.generation.llm import get_llm
from src.generation.rag_pipeline import generate_answer

# Initialize embedding model
embedding_model = get_embedding_model()

# Connect to existing ChromaDB
vector_store = get_vector_store(embedding_model)

# Initialize LLM
llm = get_llm()

# Ask a question
question = "What are Apple's major business risks?"

# Generate answer
answer = generate_answer(
    vector_store=vector_store,
    llm=llm,
    question=question
)

print("\nQuestion:", question)
print("\nAnswer:", answer)