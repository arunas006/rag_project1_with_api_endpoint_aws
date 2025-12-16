""" RAGAS Evaluator Module """
import asyncio
import time
from typing import List, Dict, Any

from datasets import Dataset
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

class RAGASEvaluator:
    """ RAGAS Evaluator for RAG Systems """

    def __init__(self):
        logger.info("Initializing RAGAS Evaluator")
        self.settings = get_settings()
        eval_llm_model = self.settings.ragas_llm_model or self.settings.llm_model
        eval_llm_temperature = self.settings.ragas_llm_temperature or self.settings.llm_temperature
        eval_embedding_model = self.settings.ragas_embedding_model or self.settings.embedding_model

        self.llm = ChatOpenAI(model_name=eval_llm_model,
                              temperature=eval_llm_temperature,
                              openai_api_key=self.settings.openai_api_key)
        self.embeddings = OpenAIEmbeddings(model=eval_embedding_model,
                                           openai_api_key=self.settings.openai_api_key)
        
        self.metrics = [
            faithfulness,
            answer_relevancy]
        
        logger.info(f"RAGAS Evaluator initialized with LLM: {eval_llm_model}, "
                    f"Embedding Model: {eval_embedding_model}"
                    f", Metrics: {[metric.name for metric in self.metrics]}")
        
    async def aevaluate(self,
                        question: str,
                        answer: str,
                        contexts: list[str]) -> dict[str, Any]:
        
        """ Evaluate RAG system using RAGAS """
        logger.info("Starting RAGAS evaluation")
        start_time = time.time()
        
        try:
            dataset = self._prepare_dataset(question, answer, contexts)
            results = await asyncio.to_thread(
                self._evaluate_with_timeout,
                dataset 
            )
            evaluation_time_ms = (time.time() - start_time) * 1000

            scores = {
                "faithfulness": float(results['faithfulness']) if 'faithfulness' in results else None,
                "answer_relevancy": float(results['answer_relevancy']) if 'answer_relevancy' in results else None,
                "evaluation_time_ms": round(evaluation_time_ms, 2),
                "error": None
            }
            if self.settings.ragas_log_results:
                logger.info(
                    f"Evaluation completed - "
                    f"faithfulness={scores['faithfulness']}, "
                    f"answer_relevancy={scores['answer_relevancy']}, "
                    f"time={scores['evaluation_time_ms']}ms"
                )
            return scores
        
        except Exception as e:
            logger.warning(f"RAGAS evaluation failed: {e}")
            return self._handler_evaluation_error(e)
        
    def _prepare_dataset(self,
                         question: str,
                         answer: str,
                         contexts: list[str]) -> Dataset:
            
            """ Prepare dataset for RAGAS evaluation """
            data = {
                "question": [question], 
                "answer": [answer],
                "contexts": [contexts]
            }
            dataset = Dataset.from_dict(data)
            logger.info("Dataset prepared for RAGAS evaluation")
            return dataset
    
    def _evaluate_with_timeout(self,
                                dataset: Dataset) -> Dict[str, Any]:
        """ Evaluate with timeout handling """
        result=evaluate(
                dataset=dataset,
                llm=self.llm,
                embeddings=self.embeddings,
                metrics=self.metrics,
        )

        return result.to_pandas().to_dict(orient="records")[0]
    
    def _handler_evaluation_error(self,
                                  error: Exception) -> Dict[str, Any]:
        """ Handle evaluation errors """

        logger.error(f"Error during RAGAS evaluation: {error}")
        return {
            "faithfulness": None,
            "answer_relevancy": None,
            "evaluation_time_ms": None,
            "error": str(error)
        }   
    

      
        

