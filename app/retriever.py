"""
ChromaDB vector store and BM25 hybrid retriever using Reciprocal Rank Fusion (RRF).

Notebook Mapping:
- From Cell 24: Build/load persistent ChromaDB collection with OpenAIEmbeddings
- From Cell 25: Tokenization, BM25Okapi keyword index, and hybrid RRF retrieval
"""

import re
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi

from app.chunker import load_or_build_documents
from app.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_MODEL,
)



def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for BM25 keyword search."""
    return re.findall(r"[a-z0-9]+", text.lower())



class HybridRetriever:
    """Combines ChromaDB semantic search and BM25 keyword search via RRF."""

    def __init__(self):
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is required to initialize embeddings.")

        self.all_docs: list[Document] = load_or_build_documents()
        self.embeddings = OpenAIEmbeddings(
            model=OPENAI_EMBEDDING_MODEL,
            api_key=OPENAI_API_KEY,
        )

        
        self.vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(CHROMA_DIR),
        )
        if self.vectorstore._collection.count() != len(self.all_docs):
            if self.vectorstore._collection.count() > 0:
                self.vectorstore.delete_collection()
                self.vectorstore = Chroma(
                    collection_name=CHROMA_COLLECTION_NAME,
                    embedding_function=self.embeddings,
                    persist_directory=str(CHROMA_DIR),
                )
            self.vectorstore.add_documents(
                documents=self.all_docs,
                ids=[d.metadata["chunk_id"] for d in self.all_docs],
            )

       
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.all_docs])

    def retrieve(self, query: str, k: int = 6) -> list[Document]:
        """Return top-k deduplicated chunks fused via Reciprocal Rank Fusion."""
        vec_docs = self.vectorstore.similarity_search(query, k=10)
        scores = self.bm25.get_scores(tokenize(query))
        bm25_idx = sorted(range(len(self.all_docs)), key=lambda i: scores[i], reverse=True)[:10]
        bm25_docs = [self.all_docs[i] for i in bm25_idx if scores[i] > 0]

        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}
        for rank, doc in enumerate(vec_docs):
            cid = doc.metadata["chunk_id"]
            doc_map[cid] = doc
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)
        for rank, doc in enumerate(bm25_docs):
            cid = doc.metadata["chunk_id"]
            doc_map[cid] = doc
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)

        top_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:k]
        return [doc_map[cid] for cid in top_ids]
