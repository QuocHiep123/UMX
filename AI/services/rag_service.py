from typing import List, Dict, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from services.embedding_service import EmbeddingService
from config.settings import settings

class RAGService:
    """Service để thực hiện Retrieval-Augmented Generation"""
    
    def __init__(self):
        # Khởi tạo LLM
        self.llm = ChatGoogleGenerativeAI(
            model=settings.LLM_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.7,
            convert_system_message_to_human=True
        )
        
        # Khởi tạo embedding service
        self.embedding_service = EmbeddingService()
        self.embedding_service.load_vectorstore()
        
        # Tạo retriever
        self.retriever = self.embedding_service.vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )
        
        # Tạo prompt template
        self.prompt_template = self._create_prompt_template()
        
        # Tạo QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt_template}
        )
    
    def _create_prompt_template(self) -> PromptTemplate:
        """Tạo prompt template cho RAG"""
        template = """Bạn là một trợ lý AI thông minh và hữu ích. Nhiệm vụ của bạn là trả lời câu hỏi dựa trên ngữ cảnh được cung cấp.

Ngữ cảnh:
{context}

Câu hỏi: {question}

Hướng dẫn:
1. Chỉ trả lời dựa trên thông tin trong ngữ cảnh được cung cấp
2. Nếu không tìm thấy thông tin, hãy nói rõ "Tôi không tìm thấy thông tin này trong tài liệu"
3. Trả lời bằng tiếng Việt, rõ ràng và chi tiết
4. Nếu có thể, trích dẫn nguồn thông tin

Trả lời:"""
        
        return PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
    
    def query(self, question: str) -> Dict:
        """Thực hiện query với RAG"""
        try:
            # Lấy relevant documents trước
            relevant_docs = self.embedding_service.similarity_search_with_score(
                question, k=4
            )
            
            # Thực hiện query
            result = self.qa_chain.invoke({"query": question})
            
            # Format response
            response = {
                "answer": result["result"],
                "source_documents": [
                    {
                        "content": doc.page_content[:200] + "...",
                        "source": doc.metadata.get("source", "unknown"),
                        "page": doc.metadata.get("page", "N/A")
                    }
                    for doc in result["source_documents"]
                ],
                "relevance_scores": [
                    {
                        "source": doc.metadata.get("source", "unknown"),
                        "score": float(score)
                    }
                    for doc, score in relevant_docs
                ]
            }
            
            return response
        
        except Exception as e:
            return {
                "error": str(e),
                "answer": "Xin lỗi, đã có lỗi xảy ra khi xử lý câu hỏi của bạn."
            }
    
    def batch_query(self, questions: List[str]) -> List[Dict]:
        """Xử lý nhiều câu hỏi cùng lúc"""
        return [self.query(q) for q in questions]
