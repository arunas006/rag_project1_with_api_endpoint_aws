""" Document processing module for loading, parsing, and chunking documents. """

import tempfile
from pathlib import Path
from typing import BinaryIO

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

class DocumentsProcessor:
    """ Processing the Documents for RAG"""

    supported_files = {".pdf", ".txt", ".csv"}

    def __init__(self,
                 chunk_size: int | None = None,
                 chunk_overlap: int | None = None):
        
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

        logger.info(f"DocumentsProcessor initialized with chunk_size={self.chunk_size} "
                    f"and chunk_overlap={self.chunk_overlap}")

    def load_pdf(self, file_path: str | Path) -> list[Document]:

        """ Load PDF document """
        file_path = Path(file_path)

        if not file_path.exists() or file_path.suffix.lower() != ".pdf":
            logger.error(f"File not found or unsupported format: {file_path}")
            raise FileNotFoundError(f"File not found or unsupported format: {file_path}")
        
        logger.info(f"Loading PDF file: {file_path.name}")

        loader = PyPDFLoader(str(file_path))
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} pages from PDF: {file_path.name}")
        return documents

    def load_text(self, file_path: str | Path) -> list[Document]:

        """ Load Text document """
        file_path = Path(file_path)

        if not file_path.exists() or file_path.suffix.lower() != ".txt":
            logger.error(f"File not found or unsupported format: {file_path}")
            raise FileNotFoundError(f"File not found or unsupported format: {file_path}")
        
        logger.info(f"Loading Text file: {file_path.name}")
        loader = TextLoader(str(file_path), encoding="utf-8")
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} documents from Text file: {file_path.name}")
        return documents
    
    def load_csv(self, file_path: str | Path) -> list[Document]:

        """ Load CSV document """
        file_path = Path(file_path)

        if not file_path.exists() or file_path.suffix.lower() != ".csv":
            logger.error(f"File not found or unsupported format: {file_path}")
            raise FileNotFoundError(f"File not found or unsupported format: {file_path}")
        
        logger.info(f"Loading CSV file: {file_path.name}")
        loader = CSVLoader(str(file_path))
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} documents from CSV file: {file_path.name}")
        return documents
    
    def load_file(self,file_path: str | Path) -> list[Document]:

        """ Load document based on file extension """
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()
        
        loaders = {
            ".pdf": self.load_pdf,
            ".txt": self.load_text,
            ".csv": self.load_csv
        }

        return loaders[suffix](file_path)
    
    def load_uploaded_file(self, file: BinaryIO, filename: str) -> list[Document]:

        """ Load document from uploaded file """
        suffix = Path(filename).suffix.lower()

        if suffix not in self.supported_files:
            logger.error(f"Unsupported file format: {suffix}")
            raise ValueError(f"Unsupported file format: {suffix}")
        
        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp_file.write(file.read())
        tmp_file.flush()
        tmp_path = tmp_file.name
        tmp_file.close()  

        try:
            documents = self.load_file(tmp_path)
            for doc in documents:
                doc.metadata["source"] = filename
                logger.info(f"Loaded {len(documents)} documents from uploaded file: {filename}")
            return documents
            
        finally:
            Path(tmp_file.name).unlink(missing_ok=True)

    def split_documents(self, documents: list[Document]) -> list[Document]:

        """ Split documents into chunks """
        all_chunks = []
        for doc in documents:
            chunks = self.text_splitter.split_documents([doc])
            all_chunks.extend(chunks)
        
        logger.info(f"Split {len(documents)} documents into {len(all_chunks)} chunks")
        return all_chunks
    
    def process_upload(self, file: BinaryIO, filename: str) -> list[Document]:

        """ Process uploaded file: load and split into chunks """
        documents = self.load_uploaded_file(file, filename)
        chunked_documents = self.split_documents(documents)
        logger.info(f"Processed uploaded file: {filename}, total chunks created: {len(chunked_documents)}")
        return chunked_documents
