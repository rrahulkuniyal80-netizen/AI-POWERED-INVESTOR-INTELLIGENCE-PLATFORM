from pathlib import Path
from docling.document_converter import DocumentConverter


def load_document(file_path: str):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    converter = DocumentConverter()
    result = converter.convert(str(path))

    docling_document = result.document

    return docling_document