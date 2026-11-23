
from src.ingestion.document_loader import load_document
from src.ingestion.text_processor import split_documents

# Load Apple PDF
documents = load_document("data/raw_pdfs/2024_Apple.pdf")

# Split documents
chunks = split_documents(documents)

# Display statistics
print("Original PDF pages:", len(documents))
print("Total chunks generated:", len(chunks))

chunk_sizes = [len(chunk.page_content) for chunk in chunks]

print("Smallest chunk:", min(chunk_sizes))
print("Largest chunk:", max(chunk_sizes))
print("Average chunk size:", round(sum(chunk_sizes) / len(chunk_sizes)))

# Inspect first 3 chunks
for i, chunk in enumerate(chunks[:3], start=1):
    print(f"\n========== CHUNK {i} ==========")
    print("Metadata:", chunk.metadata)
    print("Content:\n", chunk.page_content[:500])


print("\n========== HEADING METADATA ==========\n")

for i, chunk in enumerate(chunks):
    headers = {
        key: value
        for key, value in chunk.metadata.items()
        if key.startswith("Header")
    }

    if headers:
        print(f"Chunk {i + 1}: {headers}")