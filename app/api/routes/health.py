""" Health check route  """

from datetime import datetime
from fastapi import APIRouter,HTTPException
from app import __version__
from app.api.schemas import HealthResponse,QdrantReadinessResponse
from app.core.vectorstore import VectorStoreService
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/health", tags=["Health Check"])

@router.get(
    "",
    response_model=HealthResponse,
    summary="API Health Check",
    description="Check the health status of the all the API Services."
)
async def health_check() -> HealthResponse:
    """ Endpoint to check the health status of the API. """
    logger.info("Health check requested.")
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
        version=__version__
    )

@router.get(
    "/qdrant",
    response_model=QdrantReadinessResponse,
    summary="Qdrant Readiness Check",
    description="Check the readiness status of the Qdrant vector database."
)
async def qdrant_readiness_check() -> QdrantReadinessResponse:
    """ Endpoint to check the readiness status of Qdrant. """
    logger.info("Qdrant readiness check requested.")
    try:
        vector_store= VectorStoreService()
        is_healthy = vector_store.health_check()

        if not is_healthy:
            raise HTTPException(
                status_code=503, 
                detail="Qdrant is not reachable.")
        
        collection_info = vector_store.get_collection_info()
        return QdrantReadinessResponse(
            status="ready",
            qdrant_connected=True,
            collection_info=collection_info
        )
    except Exception as e:
        logger.error(f"Qdrant readiness check failed: {e}")
        raise HTTPException(
            status_code=503, 
            detail=f"Qdrant readiness check failed: {e}"
        )

