
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_document(file_path: str):
    """
    Load a PDF document and return a list of LangChain Document objects.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF documents are supported.")

    loader = PyPDFLoader(str(path))

    documents = loader.load()

    return documents

