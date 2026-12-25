from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import ALLOWED_EXTENSIONS, CHUNK_OVERLAP, CHUNK_SIZE


def is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def load_document(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Format non supporté : {suffix}")

    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
        docs = loader.load()
    else:
        try:
            loader = TextLoader(str(file_path), encoding="utf-8")
            docs = loader.load()
        except UnicodeDecodeError:
            loader = TextLoader(str(file_path), encoding="latin-1")
            docs = loader.load()

    for doc in docs:
        doc.metadata["source"] = file_path.name
        if "page" in doc.metadata and doc.metadata["page"] is not None:
            doc.metadata["page"] = int(doc.metadata["page"]) + 1

    return docs


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    return chunks


def ingest_file(file_path: Path) -> list[Document]:
    raw_docs = load_document(file_path)
    return split_documents(raw_docs)