""" Generation OPen AI embedding for the Documents."""

from functools import lru_cache
from langchain_openai import OpenAIEmbeddings
from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

@lru_cache
def get_embeddings():

    """ Get OpenAI Embeddings with caching."""
    settings = get_settings()
    logger.info("Initializing OpenAIEmbeddings with cached configuration.")
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key
    )
    return embeddings

class EmbeddingService:
    """ Service to handle document embeddings."""

    def __init__(self):
        self.embeddings = get_embeddings()
        logger.info("EmbeddingService initialized with OpenAIEmbeddings.")

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """ Generate embeddings for a list of documents."""
        logger.info(f"Generating embeddings for {len(documents)} documents.")
        embedded_docs = self.embeddings.embed_documents(documents)
        logger.info("Embeddings generation completed.")
        return embedded_docs