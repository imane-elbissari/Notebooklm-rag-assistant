import json
import uuid
from pathlib import Path
import numpy as np
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from config import EMBEDDING_MODEL, OLLAMA_BASE_URL, STORE_DIR, TOP_K

RECORDS_FILE = STORE_DIR / "records.json"
VECTORS_FILE = STORE_DIR / "vectors.npz"


class LocalVectorStore:
    def __init__(self, store_dir: Path = STORE_DIR) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.records_path = self.store_dir / "records.json"
        self.vectors_path = self.store_dir / "vectors.npz"
        self.embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
        self.records: list[dict] = []
        self.matrix: np.ndarray | None = None
        self._load()

    def _load(self) -> None:
        if self.records_path.exists():
            with self.records_path.open("r", encoding="utf-8") as f:
                self.records = json.load(f)
        else:
            self.records = []

        if self.vectors_path.exists() and len(self.records) > 0:
            data = np.load(self.vectors_path)
            self.matrix = data["embeddings"].astype(np.float32)
        else:
            self.matrix = None

    def _save(self) -> None:
        with self.records_path.open("w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

        if self.matrix is not None and len(self.records) > 0:
            np.savez_compressed(self.vectors_path, embeddings=self.matrix)
        elif self.vectors_path.exists():
            self.vectors_path.unlink()

    def add_documents(self, documents: list[Document]) -> int:
        if not documents:
            return 0

        texts = [doc.page_content for doc in documents]
        vectors = self.embeddings.embed_documents(texts)
        new_matrix = np.array(vectors, dtype=np.float32)

        for doc, vec in zip(documents, new_matrix):
            record_id = str(uuid.uuid4())
            meta = dict(doc.metadata)
            meta["record_id"] = record_id
            self.records.append(
                {
                    "id": record_id,
                    "text": doc.page_content,
                    "metadata": meta,
                }
            )

        if self.matrix is None:
            self.matrix = new_matrix
        else:
            self.matrix = np.vstack([self.matrix, new_matrix])

        self._save()
        return len(documents)

    def similarity_search(self, query: str, k: int = TOP_K) -> list[Document]:
        if not self.records or self.matrix is None or len(self.matrix) == 0:
            return []

        query_vec = np.array(self.embeddings.embed_query(query), dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0.0:
            return []

        doc_norms = np.linalg.norm(self.matrix, axis=1)
        denom = doc_norms * query_norm
        scores = np.where(denom > 0, (self.matrix @ query_vec) / denom, -1.0)

        top_indices = np.argsort(scores)[::-1][:k]
        results: list[Document] = []
        for idx in top_indices:
            rec = self.records[int(idx)]
            meta = dict(rec["metadata"])
            meta["score"] = round(float(scores[int(idx)]), 4)
            results.append(Document(page_content=rec["text"], metadata=meta))

        return results

    def list_sources(self) -> list[dict]:
        summary: dict[str, dict] = {}
        for rec in self.records:
            meta = rec.get("metadata", {})
            source_name = meta.get("source", "source_inconnue")
            if source_name not in summary:
                summary[source_name] = {"source": source_name, "chunks": 0}
            summary[source_name]["chunks"] += 1
        return list(summary.values())

    def reset(self) -> None:
        self.records = []
        self.matrix = None
        if self.records_path.exists():
            self.records_path.unlink()
        if self.vectors_path.exists():
            self.vectors_path.unlink()