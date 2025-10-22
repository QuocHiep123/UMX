from typing import List
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from config.settings import settings
import os

class EmbeddingService:
    """Service để tạo embeddings và lưu vào vector database"""
    
    def __init__(self):
        # Khởi tạo Google Embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY
        )
        
        # Khởi tạo Chroma vector store
        self.vectorstore = None
    
    def create_vectorstore(self, chunks: List, collection_name: str = None):
        """Tạo vector store từ chunks"""
        if not collection_name:
            collection_name = settings.COLLECTION_NAME
        
        print(f"Creating vector store with {len(chunks)} chunks...")
        
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=collection_name,
            persist_directory=settings.CHROMA_PERSIST_DIR
        )
        
        print(f"✓ Vector store created successfully!")
        return self.vectorstore
    
    def load_vectorstore(self, collection_name: str = None):
        """Load existing vector store"""
        if not collection_name:
            collection_name = settings.COLLECTION_NAME
        
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=settings.CHROMA_PERSIST_DIR
        )
        
        return self.vectorstore
    
    def add_documents(self, chunks: List):
        """Thêm documents vào existing vector store"""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Call create_vectorstore() first.")
        
        self.vectorstore.add_documents(chunks)
        print(f"✓ Added {len(chunks)} chunks to vector store")
    
    def similarity_search(self, query: str, k: int = 4):
        """Tìm kiếm documents tương tự"""
        if not self.vectorstore:
            self.load_vectorstore()
        
        return self.vectorstore.similarity_search(query, k=k)
    
    def similarity_search_with_score(self, query: str, k: int = 4):
        """Tìm kiếm documents với điểm tương đồng"""
        if not self.vectorstore:
            self.load_vectorstore()
        
        return self.vectorstore.similarity_search_with_relevance_scores(query, k=k)
