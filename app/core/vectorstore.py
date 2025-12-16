""" Vector store Module"""
from functools import lru_cache
from typing import Optional,Any
from uuid import uuid4

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import get_settings
from app.utils.logger import get_logger
from app.core.embeddings import get_embeddings

logger = get_logger(__name__)
settings = get_settings()

EMBEDDING_DIMENSION = 1536  # Dimension for OpenAI embeddings

@lru_cache
def get_qdrant_client() -> QdrantClient:
    """ Initialize and return a cached Qdrant client."""

    logger.info("Initializing Qdrant client with cached configuration.")

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key
    )
    return client

class VectorStoreService:

    def __init__(self,
                 collection_name: str | None = None):
            
            self.collection_name = collection_name or settings.collection_name
            self.client = get_qdrant_client()
            self.embedding = get_embeddings()
            
            self._ensure_collection_exists()

            self.vector_store = QdrantVectorStore(
                client=self.client,
                collection_name=self.collection_name,
                embedding=self.embedding
            )
            logger.info(f"VectorStoreService initialized for collection: {self.collection_name}")

    def _ensure_collection_exists(self):

        """ Ensure the Qdrant collection exists, create if not."""
        try:
            collection_info=self.client.get_collection(collection_name=self.collection_name)
            logger.info(
                 f"Qdrant collection '{self.collection_name}' already exists."
                 f" Details: {collection_info.points_count} points.")
            
        except UnexpectedResponse:
            logger.info(f"Creating Qdrant collection '{self.collection_name}'.")
            self.client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIMENSION,
                    distance=Distance.COSINE
                )
            )

    def add_documents(self, documents: list[Document]) -> None:
         
        """ Add documents to the vector store."""
        if not documents:
            logger.warning("No documents provided to add to the vector store.")
            return []
         
        logger.info(f"Adding {len(documents)} documents to collection: {self.collection_name}")
        ids= [str(uuid4()) for _ in documents]
        self.vector_store.add_documents(documents, ids=ids)
        logger.info("Documents added successfully.")
        return ids
    
    def search(self,
               query: str,
               k: int | None = None) -> list[Document]:
         
        """ Search the vector store for similar documents."""
        k = k or settings.retrieval_k
        logger.info(f"Searching for top {k} documents similar to the query.")
        results = self.vector_store.similarity_search(query, k=k)
        logger.info(f"Search completed. Found {len(results)} documents.")
        return results
    
    def search_with_scores(self,
                           query: str,
                           k: int | None = None) -> list[tuple[Document, float]]:
         
        """ Search the vector store for similar documents with scores."""
        k = k or settings.retrieval_k
        logger.info(f"Searching for top {k} documents similar to the query with scores.")
        results = self.vector_store.similarity_search_with_score(query, k=k)
        logger.info(f"Search with scores completed. Found {len(results)} documents.")
        return results  
    
    def delete_collection(self) -> None:

        """ Delete the Qdrant collection."""
        logger.info(f"Deleting Qdrant collection: {self.collection_name}")
        self.client.delete_collection(collection_name=self.collection_name)
        logger.info("Collection deleted successfully.")

    def get_retriever(self,
                      k: int | None = None) -> Any:

        """ Get a retriever for the vector store."""
        k = k or settings.retrieval_k
        logger.info(f"Creating retriever for top {k} documents.")
        retriever = self.vector_store.as_retriever(search_kwargs={"k": k},
                                                   search_type="similarity")
    
        logger.info("Retriever created successfully.")
        return retriever
    
    def get_collection_info(self) -> dict:

        """ Get information about the Qdrant collection."""
        try:
            info = self.client.get_collection(collection_name=self.collection_name)
            return {
                "name": self.collection_name,
                "points_count": info.points_count,
                "indexed_vectors_count": info.indexed_vectors_count,
                "status": info.status.value
            }
        
        except UnexpectedResponse:
             return {
                "name": self.collection_name,
                "points_count": 0,
                "indexed_vectors_count": 0,
                "status": "not_found",
            }
    
    def health_check(self) -> bool:

        """ Perform a health check on the Qdrant client."""
        try:
            self.client.get_collections()
            logger.info("Qdrant client health check passed.")
            return True
        except Exception as e:
            logger.error(f"Qdrant client health check failed: {e}")
            return False
