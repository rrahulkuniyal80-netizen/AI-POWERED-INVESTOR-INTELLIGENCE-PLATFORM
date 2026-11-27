
from src.generation.rag_pipeline import (
    initialize_rag_pipeline,
    answer_question
)

# Initialize everything once
components = initialize_rag_pipeline(
    "data/raw_pdfs/2024_Apple.pdf"
)

# Ask questions
question = "What was Apple's net income for the fiscal year ended September 28, 2024?"

result = answer_question(
    question=question,
    components=components
)

print("\nANSWER:")
print(result["answer"])

print("\nSOURCES:")
for source in result["sources"]:
    print(
        "Page:", source.metadata.get("page_numbers"),
        "| Chunk:", source.metadata.get("chunk_index"),
        "| Score:", source.metadata.get("reranker_score")
    )
