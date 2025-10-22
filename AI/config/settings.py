import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # API Keys
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    
    # Model Settings
    LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    EMBEDDING_MODEL = "models/embedding-001"
    
    # Chunking Settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Vector Database
    CHROMA_PERSIST_DIR = "./chroma_db"
    COLLECTION_NAME = "umx_documents"
    
    # API Settings - default port changed to 8081 to avoid conflicts with other local services
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 9000))
    
    # Data Directory
    DATA_DIR = "./data"

settings = Settings()