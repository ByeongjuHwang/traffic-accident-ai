"""
RAG + Pinecone 서비스 모듈

Pinecone 벡터 DB와 OpenAI Embeddings를 사용하여
문서 기반 검색 및 답변 생성을 수행합니다.

API 키가 없는 경우 로컬 검색으로 폴백합니다.
"""

import os
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging
from dotenv import load_dotenv

load_dotenv()

from utils.constants import (
    EMBEDDING_MODEL, EMBEDDING_DIMENSION, CHUNK_SIZE_MIN, CHUNK_SIZE_MAX,
    CHUNK_OVERLAP, PINECONE_TOP_K, PINECONE_METRIC, DOCS_DIR
)
from utils.io_utils import get_docs_dir, list_docs_files, read_markdown_file

logger = logging.getLogger(__name__)


class RAGService:
    """
    RAG (Retrieval-Augmented Generation) 서비스
    
    - Pinecone: 벡터 검색
    - OpenAI: 임베딩 + 답변 생성
    - 폴백: 로컬 키워드 검색
    """
    
    def __init__(self):
        self.openai_client = None
        self.pinecone_index = None
        self.is_openai_available = False
        self.is_pinecone_available = False
        self._init_clients()
    
    def _init_clients(self) -> None:
        """API 클라이언트 초기화"""
        # OpenAI 초기화
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            try:
                from openai import OpenAI
                self.openai_client = OpenAI(api_key=openai_key)
                self.is_openai_available = True
                logger.info("OpenAI 클라이언트 초기화 완료")
            except Exception as e:
                logger.warning(f"OpenAI 초기화 실패: {e}")
        
        # Pinecone 초기화
        pinecone_key = os.getenv("PINECONE_API_KEY")
        index_name = os.getenv("PINECONE_INDEX_NAME", "accident-analysis-docs")
        
        if pinecone_key:
            try:
                from pinecone import Pinecone
                pc = Pinecone(api_key=pinecone_key)
                
                # 인덱스 존재 확인
                existing_indexes = [idx.name for idx in pc.list_indexes()]
                
                if index_name in existing_indexes:
                    self.pinecone_index = pc.Index(index_name)
                    self.is_pinecone_available = True
                    logger.info(f"Pinecone 인덱스 연결 완료: {index_name}")
                else:
                    logger.warning(f"Pinecone 인덱스가 없습니다: {index_name}")
                    # 인덱스 생성은 Admin 페이지에서 수행
            except Exception as e:
                logger.warning(f"Pinecone 초기화 실패: {e}")
    
    def create_index_if_not_exists(self) -> Tuple[bool, str]:
        """
        Pinecone 인덱스 생성 (없는 경우)
        
        Returns:
            (성공 여부, 메시지)
        """
        pinecone_key = os.getenv("PINECONE_API_KEY")
        if not pinecone_key:
            return False, "Pinecone API 키가 설정되지 않았습니다."
        
        try:
            from pinecone import Pinecone, ServerlessSpec
            pc = Pinecone(api_key=pinecone_key)
            
            index_name = os.getenv("PINECONE_INDEX_NAME", "accident-analysis-docs")
            existing_indexes = [idx.name for idx in pc.list_indexes()]
            
            if index_name in existing_indexes:
                self.pinecone_index = pc.Index(index_name)
                self.is_pinecone_available = True
                return True, f"인덱스가 이미 존재합니다: {index_name}"
            
            # 새 인덱스 생성
            cloud = os.getenv("PINECONE_CLOUD", "aws")
            region = os.getenv("PINECONE_REGION", "us-east-1")
            
            pc.create_index(
                name=index_name,
                dimension=EMBEDDING_DIMENSION,
                metric=PINECONE_METRIC,
                spec=ServerlessSpec(cloud=cloud, region=region)
            )
            
            self.pinecone_index = pc.Index(index_name)
            self.is_pinecone_available = True
            
            return True, f"인덱스 생성 완료: {index_name}"
        
        except Exception as e:
            logger.error(f"인덱스 생성 실패: {e}")
            return False, f"인덱스 생성 실패: {str(e)}"
    
    def get_embedding(self, text: str) -> Optional[List[float]]:
        """텍스트 임베딩 생성"""
        if not self.is_openai_available:
            return None
        
        try:
            response = self.openai_client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"임베딩 생성 실패: {e}")
            return None
    
    def chunk_document(self, content: str, doc_name: str) -> List[Dict[str, str]]:
        """문서를 청크로 분할"""
        chunks = []
        
        # 섹션 단위로 분할 (## 기준)
        sections = re.split(r'\n(?=##\s)', content)
        
        for section in sections:
            if not section.strip():
                continue
            
            # 섹션 제목 추출
            title_match = re.match(r'^##\s*(.+?)(?:\n|$)', section)
            section_title = title_match.group(1).strip() if title_match else "개요"
            
            # 청크 크기 체크 및 분할
            words = section.split()
            
            if len(words) <= CHUNK_SIZE_MAX:
                chunks.append({
                    "content": section.strip(),
                    "source": f"{doc_name}#{section_title}",
                    "doc_name": doc_name,
                    "section": section_title
                })
            else:
                # 긴 섹션은 추가 분할
                current_chunk = []
                current_size = 0
                
                for word in words:
                    current_chunk.append(word)
                    current_size += 1
                    
                    if current_size >= CHUNK_SIZE_MIN:
                        chunk_text = " ".join(current_chunk)
                        chunks.append({
                            "content": chunk_text,
                            "source": f"{doc_name}#{section_title}",
                            "doc_name": doc_name,
                            "section": section_title
                        })
                        # 오버랩 유지
                        current_chunk = current_chunk[-CHUNK_OVERLAP:]
                        current_size = len(current_chunk)
                
                if current_chunk:
                    chunks.append({
                        "content": " ".join(current_chunk),
                        "source": f"{doc_name}#{section_title}",
                        "doc_name": doc_name,
                        "section": section_title
                    })
        
        return chunks
    
    def upsert_documents(self, progress_callback: Optional[callable] = None) -> Tuple[bool, str, int]:
        """
        docs/ 폴더의 모든 문서를 Pinecone에 업로드
        
        Returns:
            (성공 여부, 메시지, 업로드된 청크 수)
        """
        if not self.is_openai_available:
            return False, "OpenAI API 키가 필요합니다.", 0
        
        if not self.is_pinecone_available:
            success, msg = self.create_index_if_not_exists()
            if not success:
                return False, msg, 0
        
        docs_files = list_docs_files()
        if not docs_files:
            return False, "docs/ 폴더에 문서가 없습니다.", 0
        
        total_chunks = 0
        all_vectors = []
        
        for i, doc_info in enumerate(docs_files):
            doc_path = Path(doc_info["path"])
            content = read_markdown_file(doc_path)
            
            if not content:
                continue
            
            chunks = self.chunk_document(content, doc_info["name"])
            
            for j, chunk in enumerate(chunks):
                embedding = self.get_embedding(chunk["content"])
                if embedding:
                    vector_id = f"{doc_info['name']}_{j}"
                    all_vectors.append({
                        "id": vector_id,
                        "values": embedding,
                        "metadata": {
                            "content": chunk["content"][:1000],  # 메타데이터 크기 제한
                            "source": chunk["source"],
                            "doc_name": chunk["doc_name"],
                            "section": chunk["section"]
                        }
                    })
                    total_chunks += 1
            
            if progress_callback:
                progress_callback(int((i + 1) / len(docs_files) * 100))
        
        # Pinecone에 업로드
        if all_vectors:
            try:
                # 배치로 업로드 (100개씩)
                batch_size = 100
                for i in range(0, len(all_vectors), batch_size):
                    batch = all_vectors[i:i + batch_size]
                    self.pinecone_index.upsert(vectors=batch)
                
                return True, f"{len(docs_files)}개 문서, {total_chunks}개 청크 업로드 완료", total_chunks
            except Exception as e:
                return False, f"업로드 실패: {str(e)}", 0
        
        return False, "업로드할 청크가 없습니다.", 0
    
    def search(self, query: str, top_k: int = PINECONE_TOP_K) -> List[Dict[str, Any]]:
        """
        질문에 대한 관련 문서 검색
        
        Pinecone 사용 불가 시 로컬 검색으로 폴백
        """
        if self.is_pinecone_available and self.is_openai_available:
            return self._search_pinecone(query, top_k)
        else:
            return self._search_local(query, top_k)
    
    def _search_pinecone(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Pinecone 벡터 검색"""
        embedding = self.get_embedding(query)
        if not embedding:
            return self._search_local(query, top_k)
        
        try:
            results = self.pinecone_index.query(
                vector=embedding,
                top_k=top_k,
                include_metadata=True
            )
            
            return [
                {
                    "content": match.metadata.get("content", ""),
                    "source": match.metadata.get("source", ""),
                    "score": match.score,
                    "doc_name": match.metadata.get("doc_name", "")
                }
                for match in results.matches
            ]
        except Exception as e:
            logger.error(f"Pinecone 검색 실패: {e}")
            return self._search_local(query, top_k)
    
    def _search_local(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """로컬 키워드 검색 (폴백)"""
        docs_files = list_docs_files()
        results = []
        
        query_words = set(query.lower().split())
        
        for doc_info in docs_files:
            content = read_markdown_file(Path(doc_info["path"]))
            if not content:
                continue
            
            chunks = self.chunk_document(content, doc_info["name"])
            
            for chunk in chunks:
                chunk_words = set(chunk["content"].lower().split())
                # 단순 키워드 매칭 점수
                score = len(query_words & chunk_words) / max(len(query_words), 1)
                
                if score > 0:
                    results.append({
                        "content": chunk["content"],
                        "source": chunk["source"],
                        "score": score,
                        "doc_name": chunk["doc_name"]
                    })
        
        # 점수순 정렬
        results = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
        return results
    
    def generate_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """
        검색 결과를 기반으로 답변 생성
        
        OpenAI 사용 불가 시 템플릿 기반 답변
        """
        if self.is_openai_available:
            return self._generate_with_openai(query, contexts)
        else:
            return self._generate_template(query, contexts)
    
    def _generate_with_openai(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """OpenAI로 답변 생성"""
        context_text = "\n\n".join([
            f"[출처: {ctx['source']}]\n{ctx['content']}"
            for ctx in contexts
        ])
        
        prompt = f"""다음 문서 내용을 참고하여 질문에 답변해주세요.
답변 시 반드시 출처를 명시하고, 확정적 표현 대신 "~할 수 있습니다", "~가능성이 있습니다" 등의 표현을 사용하세요.
"위반이다", "사기다" 등의 확정 표현은 사용하지 마세요.

문서 내용:
{context_text}

질문: {query}

답변 (출처 포함):"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "당신은 교통사고 관련 정보를 제공하는 도우미입니다. 항상 출처를 명시하고, 확정적 표현을 피하세요."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI 답변 생성 실패: {e}")
            return self._generate_template(query, contexts)
    
    def _generate_template(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """템플릿 기반 답변 생성 (폴백)"""
        if not contexts:
            return "관련 문서를 찾을 수 없습니다. 다른 키워드로 검색해 주세요."
        
        answer = f"**질문:** {query}\n\n**관련 정보:**\n\n"
        
        for ctx in contexts:
            answer += f"📄 **{ctx['source']}** (관련도: {ctx['score']:.2f})\n"
            # 내용 요약 (첫 200자)
            content_preview = ctx['content'][:200] + "..." if len(ctx['content']) > 200 else ctx['content']
            answer += f"> {content_preview}\n\n"
        
        answer += "\n---\n⚠️ *LLM 없이 키워드 검색으로 제공된 결과입니다. OpenAI API 키를 설정하면 더 정확한 답변을 받을 수 있습니다.*"
        
        return answer
    
    def get_status(self) -> Dict[str, Any]:
        """서비스 상태 반환"""
        return {
            "openai_available": self.is_openai_available,
            "pinecone_available": self.is_pinecone_available,
            "mode": "full" if (self.is_openai_available and self.is_pinecone_available) else "fallback"
        }


# 싱글톤 인스턴스
_rag_service: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    """RAG 서비스 인스턴스 반환"""
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service


def search_documents(query: str, top_k: int = PINECONE_TOP_K) -> List[Dict[str, Any]]:
    """문서 검색 편의 함수"""
    service = get_rag_service()
    return service.search(query, top_k)


def generate_rag_answer(query: str) -> Tuple[str, List[Dict[str, Any]]]:
    """RAG 답변 생성 편의 함수"""
    service = get_rag_service()
    contexts = service.search(query)
    answer = service.generate_answer(query, contexts)
    return answer, contexts
