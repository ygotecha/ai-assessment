import hashlib
from pathlib import Path
import pypdf
import chromadb
from sentence_transformers import SentenceTransformer
from question_2 import config


class PDFProcessor:
    def __init__(self):
        self.model = SentenceTransformer(config.EMBED_MODEL)
        self.client = chromadb.PersistentClient(path=config.DB_PATH)
        self.col_name = self._collection_id()

    def load(self) -> "PDFProcessor":
        if self._cached():
            print("Embeddings found — skipping PDF processing.")
        else:
            print("Extracting & embedding PDF (one-time)")
            chunks = self._extract_chunks()
            self._embed_and_store(chunks)
            print(f"Cached {self._collection().count()} chunks to {config.DB_PATH}")
        return self

    def query(self, text: str, n: int = config.TOP_K_CHUNKS) -> list[str]:
        vec = self.model.encode([text]).tolist()
        res = self._collection().query(query_embeddings=vec, n_results=n)
        return res["documents"][0] if res["documents"] else []

    def sampled_text(self, max_chars: int = 12_000) -> str:
        docs = self._collection().get(include=["documents"])["documents"]
        if not docs:
            return ""
        step = max(1, len(docs) // 30)
        sample = docs[::step]
        text = " ".join(sample)
        return text[:max_chars]

    def _collection_id(self) -> str:
        with open(config.PDF_PATH, "rb") as f:
            digest = hashlib.md5(f.read(4096)).hexdigest()[:10]
        return f"syllabus_{digest}"

    def _cached(self) -> bool:
        try:
            return self._collection().count() > 0
        except Exception:
            return False

    def _collection(self):
        return self.client.get_or_create_collection(self.col_name)

    def _extract_chunks(self, chunk_size: int = 600) -> list[dict]:
        reader = pypdf.PdfReader(config.PDF_PATH)
        chunks, buffer = [], ""

        for page_num, page in enumerate(reader.pages):
            buffer += (page.extract_text() or "") + " "

            while len(buffer) >= chunk_size:
                chunks.append({"text": buffer[:chunk_size], "page": page_num + 1})
                buffer = buffer[chunk_size // 2:]

        if buffer.strip():
            chunks.append({"text": buffer, "page": len(reader.pages)})

        return chunks

    def _embed_and_store(self, chunks: list[dict]) -> None:
        col = self._collection()
        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True,
                                       batch_size=64).tolist()
        col.add(
            documents=texts,
            embeddings=embeddings,
            ids=[f"c{i}" for i in range(len(chunks))],
            metadatas=[{"page": c["page"]} for c in chunks],
        )
