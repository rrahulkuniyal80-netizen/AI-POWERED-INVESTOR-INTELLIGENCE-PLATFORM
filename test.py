from src.ingestion.document_loader import load_document

documents = load_document("data/raw_pdfs/2024_Apple.pdf")

for doc in documents:
    print(
        f"\nPDF page: {doc.metadata.get('page')} | "
        f"Page label: {doc.metadata.get('page_label')}"
    )
    print(doc.page_content[:350].replace("\n", " "))