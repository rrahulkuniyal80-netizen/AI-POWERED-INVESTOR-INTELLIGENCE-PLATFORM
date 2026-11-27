from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from langchain_core.documents import Document


def split_documents(document, source):

    tokenizer = HuggingFaceTokenizer.from_pretrained(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        max_tokens=256
    )

    chunker = HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True
    )

    chunks = []

    for index, chunk in enumerate(chunker.chunk(document)):

        # Contextualized Markdown-like chunk text
        chunk_text = chunker.contextualize(chunk)

        # Extract page numbers
        page_numbers = sorted({
            prov.page_no
            for item in chunk.meta.doc_items
            for prov in item.prov
        })

        # Convert to LangChain Document
        langchain_doc = Document(
            page_content=chunk_text,
            metadata={
                "source": source,
                "chunk_index": index,
                "headings": chunk.meta.headings or [],
                "page_numbers": page_numbers
            }
        )

        chunks.append(langchain_doc)

    return chunks