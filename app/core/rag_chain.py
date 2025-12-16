""" RAG Chain Module """

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from app.config import get_settings
from app.utils.logger import get_logger
from app.core.vectorstore import VectorStoreService

logger = get_logger(__name__)
settings = get_settings()

RAG_PROMPT_TEMPLATE = """
You are a knowledgeable assistant.
Answer the question based on the context provided.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Ensure your answer is concise and to the point and do not include any external references or 
haulcinations.
Context:
{context}
question: {question}

        """
def format_docs(docs: list[Document]) -> str:
    """ Format documents into a single string """
    formatted = "\n\n".join(doc.page_content for doc in docs)
    return formatted

class RAGChain:

    def __init__(self,vector_store_service: VectorStoreService | None = None):

        """ Initialize RAG Chain with LLM and Vector Store """
        self.vector_store_service = vector_store_service or VectorStoreService()
        self.retriever = self.vector_store_service.get_retriever()
        self._evaluator = None  # Placeholder for RAGAS evaluator if needed
        self.llm = ChatOpenAI(
            model_name=settings.llm_model,
            temperature=settings.llm_temperature,
            openai_api_key=settings.openai_api_key
        )
        self.prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
        self.output_parser = StrOutputParser()

        logger.info("RAGChain initialized with LLM and prompt template.")

        self.chain = (
            {
            "question": RunnablePassthrough(),
            "context": self.retriever | format_docs,

        }
        | self.prompt
        | self.llm
        | self.output_parser
        )
        logger.info("RAGChain processing chain constructed.")

    @property
    def evaluator(self):
        if self._evaluator is None:
            # Lazy load evaluator if needed
            from app.core.ragas_evaluator import RAGASEvaluator
            self._evaluator = RAGASEvaluator()
        return self._evaluator
    
    async def aquery(self,question: str) -> str:
        """ Asynchronous query to RAG Chain """
        logger.info("Processing RAGChain asynchronous query.")
        try:
            answer = await self.chain.ainvoke(question)
            logger.info("RAGChain query processed successfully.")
            return answer
        except Exception as e:
            logger.error(f"Error during RAGChain query: {e}")
            raise e
        
    async def aquery_with_sources(self, question: str) -> dict:
        """ Asynchronous query to RAG Chain with sources """
        logger.info("Processing RAGChain asynchronous query with sources.")
        try:
            docs = self.retriever.invoke(question)
            answer = await self.chain.ainvoke(question)
            sources = [
                {
                    "content": (doc.page_content),
                    "source": doc.metadata
                }
                for doc in docs
            ]
            logger.info("RAGChain query with sources processed successfully.")
            return {
                "answer" : answer,
                "sources": sources
            }
        except Exception as e:
            logger.error(f"Error during RAGChain query with sources: {e}")
            raise e
        
    async def aquery_with_evaluate(self, question: str,include_source:bool=True) -> dict:
        """ Asynchronous query to RAG Chain with evaluation """
        logger.info("Processing RAGChain asynchronous query with evaluation.")
        try:
            result = await self.aquery_with_sources(question)
            answer = result["answer"]
            sources = result["sources"]
            contexts =[src["content"] for src in sources]

            try:
                evaluation = await self.evaluator.aevaluate(
                    question=question,
                    answer=answer,
                    contexts=contexts
                )
                logger.info("RAGChain query with evaluation processed successfully.")
            except Exception as eval_e:
                logger.warning(f"Evaluation failed: {eval_e}")
                evaluation = {
                    "faithfulness": None,
                    "answer_relevancy": None,
                    "evaluation_time_ms": None,
                    "error": str(eval_e)
                }
            return {
                "answer": answer,
                "sources": result["sources"],
                "evaluation": evaluation
            }
        except Exception as e:
            logger.error(f"Error during RAGChain query with evaluation: {e}")
            raise e
        
    def stream(self, question: str):
        """ Stream response from RAG Chain """
        try:
            
            for token in self.chain.stream(question):
                yield token
            logger.info("RAGChain streaming query processed successfully.")
        except Exception as e:
            logger.error(f"Error during RAGChain streaming query: {e}")
            raise e
