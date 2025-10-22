from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader
)
import os
from pathlib import Path

class ChunkingService:
    """Service để chia nhỏ documents thành chunks"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_document(self, file_path: str):
        """Load document dựa trên file extension"""
        file_extension = Path(file_path).suffix.lower()
        
        loaders = {
            '.txt': TextLoader,
            '.pdf': PyPDFLoader,
            '.docx': Docx2txtLoader,
            '.doc': Docx2txtLoader,
            '.xlsx': UnstructuredExcelLoader,
            '.xls': UnstructuredExcelLoader
        }
        
        loader_class = loaders.get(file_extension)
        if not loader_class:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        loader = loader_class(file_path)
        return loader.load()
    
    def chunk_documents(self, documents: List) -> List:
        """Chia documents thành chunks nhỏ hơn"""
        return self.text_splitter.split_documents(documents)
    
    def process_directory(self, directory_path: str) -> List:
        """Process tất cả documents trong directory"""
        all_chunks = []
        
        for root, _, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    print(f"Processing: {file_path}")
                    documents = self.load_document(file_path)
                    chunks = self.chunk_documents(documents)
                    all_chunks.extend(chunks)
                    print(f"✓ Created {len(chunks)} chunks from {file}")
                except Exception as e:
                    print(f"✗ Error processing {file}: {str(e)}")
        
        return all_chunks
    
    def get_chunk_info(self, chunks: List) -> Dict:
        """Lấy thông tin về chunks"""
        return {
            "total_chunks": len(chunks),
            "avg_chunk_size": sum(len(chunk.page_content) for chunk in chunks) / len(chunks) if chunks else 0,
            "sources": list(set(chunk.metadata.get('source', 'unknown') for chunk in chunks))
        }