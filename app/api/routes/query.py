""" Query related routes   """

import time
from fastapi import APIRouter,HTTPException
from fastapi.responses import StreamingResponse

from app.api.schemas import (
    ErrorResponse,
    EvaluationScore,
    QueryRequest,
    QueryResponse,
    SourceDocument
)
from app.core.rag_chain import RAGChain
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/query",
    tags=["Query"]
)

@router.post(
    "",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid query request"},
        500: {"model": ErrorResponse, "description": "Processing error"}
    },
    summary="Ask question to the RAG system",
    description="Submit query to AI RAG model based on the ingested documents."
)
async def query_rag(request: QueryRequest) -> QueryResponse:

    """ Endpoint to query the RAG system """
    logger.info(f"Received query: {request.question[:50]}..."
                f" Include sources: {request.include_sources}, "
                f"Enable evaluation: {request.enable_evaluation}")

    start_time = time.time()
    

    try:
        rag_chain = RAGChain()
        if request.enable_evaluation:
            result = await rag_chain.aquery_with_evaluate(question=request.question,
                                                          include_source=request.include_sources)
            sources = (
                [
                    SourceDocument(
                        content=src["context"],
                        metadata=src["source"]
                    )
                    for src in result["sources"]
                ]
                if request.include_sources else None
            )
            answer = result["answer"]
            evaluation = EvaluationScore(**result["evaluation"])

        elif request.include_sources:
            result = await rag_chain.aquery_with_sources(request.question)
            sources = [
                SourceDocument(
                    content=src["content"],
                    metadata=src["source"]
                )
                for src in result["sources"]
            ]
            answer = result["answer"]
            evaluation = None

        else:
            answer = await rag_chain.aquery(request.question)
            sources = None
            evaluation = None
        processing_time_ms = (time.time() - start_time) * 1000

        logger.info(f"Query processed in {processing_time_ms:.2f} ms"
                    f"evaluation: {request.enable_evaluation}, "
                    f"sources included: {request.include_sources}")
        
        return QueryResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            processing_time_ms=round(processing_time_ms, 2),
            evaluation=evaluation
        )
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail="Error processing query")
    
@router.get(
    "/stream",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid query request"},
        500: {"model": ErrorResponse, "description": "Processing error"}
    },
    summary="Stream answer from the RAG system",
    description="Stream answer from AI RAG model based on the ingested documents."
)
async def stream_rag_answer(question: str):

    """ Endpoint to stream answer from the RAG system """
    logger.info(f"Received streaming query: {question[:50]}...")

    try:
        rag_chain = RAGChain()
        answer_generator = rag_chain.stream(question)

        async def event_generator():
            for chunk in answer_generator:
                yield chunk

        logger.info("Streaming response initiated.")
        return StreamingResponse(event_generator(),
                                 media_type="text/plain")
    except Exception as e:
        logger.error(f"Error streaming query: {e}")
        raise HTTPException(status_code=500, detail="Error streaming query")
    

@router.post(
    "/search",
    responses={
        500: {"model": ErrorResponse, "description": "Search error"}
    },
    summary="Search documents relavent documents",
    description="Search relavent documents from the ingested documents based on the query without generating answer."
)
async def search_documents(request: QueryRequest) -> dict:

    """ Endpoint to search relevant documents """
    logger.info(f"Received document search query: {request.question[:50]}...")

    try:
        from app.core.vectorstore import VectorStoreService
        vector_store = VectorStoreService()
        docs = vector_store.search_with_scores(request.question)

        documents = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "reliance_score": round(score,2)
            }
            for doc, score in docs
        ]

        logger.info(f"Document search completed. Found {len(documents)} documents.")
        return {
            "question": request.question,
            "documents": documents,
            "count": len(documents)
        }
    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        raise HTTPException(status_code=500, detail="Error searching documents")