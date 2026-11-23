
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter
)


def split_documents(documents):

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = []

    for document in documents:

        
        splits = markdown_splitter.split_text(
            document.page_content
        )

        
        final_splits = recursive_splitter.split_documents(splits)

        for split in final_splits:
            split.metadata.update(document.metadata)

        chunks.extend(final_splits)

    return chunks
