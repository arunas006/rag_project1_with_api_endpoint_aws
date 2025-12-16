""" Document API routes.   """
from fastapi import APIRouter, HTTPException, UploadFile, File

from app.api.schemas import (
    DocumentListResponse,
    DocumentUploadResponse,
    ErrorResponse
)
from app.core.documents_processor import DocumentsProcessor
from app.core.vectorstore import VectorStoreService
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

@router.post("/upload",
             response_model=DocumentUploadResponse,
             responses={
                 400 : {"model": ErrorResponse, "description": "Invalid file upload"},
                 500 : {"model": ErrorResponse, "description": "Processing error"}
             },
             summary="Upload a document for RAG processing",
             description="Upload a document (PDF, TXT, CSV) to be processed and stored in the vector database for RAG.")

async def upload_document(
    file: UploadFile = File(...), describe="The document file to upload") -> DocumentUploadResponse:

    logger.info(f"Received document upload request: {file.filename}")
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    try:
        processor = DocumentsProcessor()
        chunks = processor.process_upload(file.file, file.filename)
        if not chunks:
            raise HTTPException(status_code=400, 
                                detail="No valid content found in the uploaded document")
        
        vector_store_service = VectorStoreService()
        doc_ids = vector_store_service.add_documents(chunks)

        logger.info(f"Document {file.filename} processed into {len(chunks)} chunks.")

        return DocumentUploadResponse(
            message="Document uploaded and processed successfully",
            filename=file.filename,
            chunk_size=len(chunks),
            document_ids=doc_ids
        )
    
    except ValueError as e:
        logger.error(f"Invalid File uploaded {file.filename}: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error processing document {file.filename}: {e}")
        raise HTTPException(status_code=500, detail="Error processing the document")
    
@router.get(
    "/info",
    response_model=DocumentListResponse,
    summary="Get information about stored documents",
    description="Retrieve information about the documents stored in the vector database.",
)
async def get_documents_info() -> DocumentListResponse:
    logger.info("Received request for document information.")
    try:
        vector_store_service = VectorStoreService()
        collection_info = vector_store_service.get_collection_info()
        
        return DocumentListResponse(
            collection_name=collection_info["name"],
            total_documents=collection_info["points_count"],
            status=collection_info["status"]
        )
    except Exception as e:
        logger.error(f"Error retrieving document information: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving document information")
    
@router.delete(
    "/collection",
    responses = {
        200 :{"description":"Collection deleted successfully."},
        500 : {"model": ErrorResponse, "description": "Error deleting collection"}
    },
    summary="Delete the vector database collection",
    description="Delete the entire vector database collection storing the documents."
)
async def delete_collection() -> dict:
    logger.info("Received request to delete vector database collection.")
    try:
        vector_store_service = VectorStoreService()
        vector_store_service.delete_collection()
        logger.info("Vector database collection deleted successfully.")
        return {"message": "Collection deleted successfully."}
    except Exception as e:
        logger.error(f"Error deleting vector database collection: {e}")
        raise HTTPException(status_code=500, detail="Error deleting collection")
