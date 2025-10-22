from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from contextlib import asynccontextmanager
import uvicorn
import os
import sys
from pathlib import Path

# Add parent directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.chunking_service import ChunkingService
from services.embedding_service import EmbeddingService
from services.rag_service import RAGService
from config.settings import settings

# Initialize services globally
chunking_service = ChunkingService()
embedding_service = EmbeddingService()
rag_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    # Startup
    global rag_service
    try:
        rag_service = RAGService()
        print("✓ RAG Service initialized successfully")
    except Exception as e:
        print(f"Warning: Could not initialize RAG service: {e}")
        print("You may need to index documents first")
    
    yield
    
    # Shutdown (if needed)
    print("Shutting down...")

app = FastAPI(
    title="UMX RAG API",
    description="API for Retrieval-Augmented Generation with Gemini 2.5 Flash",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class QueryRequest(BaseModel):
    question: str
    k: int = 4

class QueryResponse(BaseModel):
    answer: str
    source_documents: List[dict]
    relevance_scores: Optional[List[dict]] = None

class BatchQueryRequest(BaseModel):
    questions: List[str]

class IndexRequest(BaseModel):
    directory_path: Optional[str] = None

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "message": "UMX RAG API is running",
        "version": "1.0.0"
    }

@app.post("/index", tags=["Indexing"])
async def index_documents(request: IndexRequest):
    """
    Index documents từ directory
    """
    try:
        directory = request.directory_path or settings.DATA_DIR
        
        if not os.path.exists(directory):
            raise HTTPException(status_code=404, detail=f"Directory not found: {directory}")
        
        # Process documents
        print(f"Processing documents from: {directory}")
        chunks = chunking_service.process_directory(directory)
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No documents found to index")
        
        # Create embeddings and vector store
        embedding_service.create_vectorstore(chunks)
        
        # Reinitialize RAG service
        global rag_service
        rag_service = RAGService()
        
        chunk_info = chunking_service.get_chunk_info(chunks)
        
        return {
            "status": "success",
            "message": "Documents indexed successfully",
            "details": chunk_info
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload", tags=["Indexing"])
async def upload_file(file: UploadFile = File(...)):
    """
    Upload và index một file
    """
    try:
        # Save uploaded file
        file_path = os.path.join(settings.DATA_DIR, file.filename)
        os.makedirs(settings.DATA_DIR, exist_ok=True)
        
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Process file
        documents = chunking_service.load_document(file_path)
        chunks = chunking_service.chunk_documents(documents)
        
        # Add to vector store
        if embedding_service.vectorstore is None:
            embedding_service.create_vectorstore(chunks)
        else:
            embedding_service.add_documents(chunks)
        
        return {
            "status": "success",
            "message": f"File {file.filename} uploaded and indexed",
            "chunks_created": len(chunks)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query(request: QueryRequest):
    """
    Thực hiện query với RAG
    """
    if not rag_service:
        raise HTTPException(
            status_code=503, 
            detail="RAG service not initialized. Please index documents first."
        )
    
    try:
        result = rag_service.query(request.question)
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query/batch", tags=["RAG"])
async def batch_query(request: BatchQueryRequest):
    """
    Xử lý nhiều câu hỏi cùng lúc
    """
    if not rag_service:
        raise HTTPException(
            status_code=503,
            detail="RAG service not initialized. Please index documents first."
        )
    
    try:
        results = rag_service.batch_query(request.questions)
        return {
            "status": "success",
            "results": results
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search", tags=["Search"])
async def similarity_search(query: str, k: int = 4):
    """
    Tìm kiếm documents tương tự
    """
    try:
        results = embedding_service.similarity_search_with_score(query, k=k)
        
        return {
            "query": query,
            "results": [
                {
                    "content": doc.page_content[:300] + "...",
                    "score": float(score),
                    "metadata": doc.metadata
                }
                for doc, score in results
            ]
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True
    )