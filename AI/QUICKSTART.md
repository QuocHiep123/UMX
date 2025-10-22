# UMX RAG System - Quick Start Guide

## 🚀 Hướng dẫn nhanh

### 1. Cài đặt môi trường

```powershell
# Activate conda environment
conda activate env_umx

# Install required packages
pip install -r requirements.txt
```

### 2. Cấu hình API Key

```powershell
# Copy file .env.example thành .env
cp .env.example .env

# Sửa file .env và thêm Google API Key của bạn
# Lấy API key tại: https://makersuite.google.com/app/apikey
```

### 3. Thêm documents vào thư mục data

```powershell
# Tạo thư mục data (nếu chưa có)
mkdir data

# Copy các file documents (.txt, .pdf, .docx, .xlsx) vào thư mục data
```

### 4. Chạy demo script

```powershell
cd AI
python demo.py
```

### 5. Chạy API server

```powershell
cd AI/api
python main.py
```

Server sẽ chạy tại: `http://localhost:8000`

## 📚 API Endpoints

### Health Check
```
GET http://localhost:8000/
```

### Index Documents
```
POST http://localhost:8000/index
Content-Type: application/json

{
  "directory_path": "./data"  // Optional, mặc định là ./data
}
```

### Upload File
```
POST http://localhost:8000/upload
Content-Type: multipart/form-data

file: [your_file.pdf]
```

### Query RAG
```
POST http://localhost:8000/query
Content-Type: application/json

{
  "question": "Tài liệu này nói về gì?",
  "k": 4  // Số lượng documents liên quan
}
```

### Batch Query
```
POST http://localhost:8000/query/batch
Content-Type: application/json

{
  "questions": [
    "Câu hỏi 1?",
    "Câu hỏi 2?"
  ]
}
```

### Similarity Search
```
GET http://localhost:8000/search?query=your_search_query&k=4
```

## 🔧 Tích hợp với Frontend

### JavaScript/TypeScript Example

```javascript
// Query RAG system
async function queryRAG(question) {
    const response = await fetch('http://localhost:8000/query', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            question: question,
            k: 4
        })
    });
    
    const result = await response.json();
    console.log('Answer:', result.answer);
    console.log('Sources:', result.source_documents);
    return result;
}

// Upload file
async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    
    const response = await fetch('http://localhost:8000/upload', {
        method: 'POST',
        body: formData
    });
    
    return await response.json();
}

// Index documents
async function indexDocuments() {
    const response = await fetch('http://localhost:8000/index', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({})
    });
    
    return await response.json();
}
```

### React Native Example

```typescript
import { useState } from 'react';

const useRAG = () => {
  const [loading, setLoading] = useState(false);
  const [answer, setAnswer] = useState('');

  const query = async (question: string) => {
    setLoading(true);
    try {
      const response = await fetch('http://localhost:8000/query', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question, k: 4 }),
      });
      
      const result = await response.json();
      setAnswer(result.answer);
      return result;
    } catch (error) {
      console.error('Error querying RAG:', error);
      throw error;
    } finally {
      setLoading(false);
    }
  };

  return { query, loading, answer };
};

export default useRAG;
```

## 📊 API Response Format

### Query Response
```json
{
  "answer": "Đây là câu trả lời dựa trên tài liệu...",
  "source_documents": [
    {
      "content": "Nội dung đoạn văn liên quan...",
      "source": "document.pdf",
      "page": 1
    }
  ],
  "relevance_scores": [
    {
      "source": "document.pdf",
      "score": 0.85
    }
  ]
}
```

## 🛠️ Troubleshooting

### Lỗi: ModuleNotFoundError
```powershell
# Cài đặt lại requirements
pip install -r requirements.txt
```

### Lỗi: API Key not found
```powershell
# Kiểm tra file .env có tồn tại và chứa GOOGLE_API_KEY
cat .env
```

### Lỗi: No documents found
```powershell
# Đảm bảo có file trong thư mục data
ls data
```

## 📝 Notes

- Model: Gemini 2.5 Flash
- Embedding: Google Generative AI Embeddings
- Vector DB: ChromaDB
- Framework: LangChain + FastAPI
- Chunk Size: 1000 characters
- Chunk Overlap: 200 characters

## 🔐 Security

**QUAN TRỌNG**: Đừng commit file `.env` vào Git. File `.env` đã được thêm vào `.gitignore`.

## 📞 Support

Nếu gặp vấn đề, vui lòng tạo issue trên GitHub repository.
