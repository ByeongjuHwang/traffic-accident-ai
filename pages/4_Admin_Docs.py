"""
Admin Docs 페이지

문서 관리 및 벡터 인덱스 업데이트
"""

import streamlit as st
from pathlib import Path
import sys

# 프로젝트 루트를 path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.io_utils import list_docs_files, read_markdown_file, format_file_size, get_docs_dir
from services.rag_pinecone import get_rag_service

st.set_page_config(
    page_title="Admin Docs - 교통사고 분석",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ 문서 관리 (Admin)")

st.markdown("""
docs/ 폴더의 문서를 관리하고, Pinecone 벡터 인덱스를 업데이트합니다.
""")

# RAG 서비스 상태
rag_service = get_rag_service()
status = rag_service.get_status()

st.markdown("---")

# === 시스템 상태 ===
st.header("🔧 시스템 상태")

col1, col2 = st.columns(2)

with col1:
    st.subheader("OpenAI API")
    if status["openai_available"]:
        st.success("✅ 연결됨")
        st.caption("임베딩 및 답변 생성 가능")
    else:
        st.error("❌ 연결 안됨")
        st.caption("OPENAI_API_KEY 환경변수를 설정해주세요.")

with col2:
    st.subheader("Pinecone")
    if status["pinecone_available"]:
        st.success("✅ 연결됨")
        st.caption("벡터 검색 가능")
    else:
        st.warning("⚠️ 연결 안됨 또는 인덱스 없음")
        st.caption("PINECONE_API_KEY와 PINECONE_INDEX_NAME을 확인해주세요.")

st.markdown("---")

# === 문서 목록 ===
st.header("📁 문서 목록")

docs_dir = get_docs_dir()
docs_files = list_docs_files()

if not docs_files:
    st.warning(f"docs/ 폴더에 문서가 없습니다. ({docs_dir})")
    st.info("마크다운(.md) 파일을 docs/ 폴더에 추가해주세요.")
else:
    st.success(f"총 {len(docs_files)}개 문서")
    
    # 테이블로 표시
    for doc in docs_files:
        col_a, col_b, col_c, col_d = st.columns([3, 1, 2, 1])
        
        with col_a:
            st.markdown(f"📄 **{doc['name']}**")
        
        with col_b:
            st.caption(format_file_size(doc['size']))
        
        with col_c:
            st.caption(doc['modified'][:10])
        
        with col_d:
            if st.button("보기", key=f"view_{doc['name']}"):
                st.session_state.view_doc = doc['name']
    
    # 문서 미리보기
    if st.session_state.get("view_doc"):
        doc_name = st.session_state.view_doc
        doc_path = docs_dir / doc_name
        
        st.markdown("---")
        st.subheader(f"📖 {doc_name}")
        
        content = read_markdown_file(doc_path)
        if content:
            with st.expander("전체 내용 보기", expanded=True):
                st.markdown(content)
        else:
            st.error("문서를 읽을 수 없습니다.")
        
        if st.button("닫기"):
            st.session_state.view_doc = None
            st.rerun()

st.markdown("---")

# === 인덱스 관리 ===
st.header("🔄 인덱스 관리")

col_idx1, col_idx2 = st.columns(2)

with col_idx1:
    st.subheader("Pinecone 인덱스 생성")
    st.caption("인덱스가 없는 경우 새로 생성합니다.")
    
    if st.button("🆕 인덱스 생성/확인", use_container_width=True):
        with st.spinner("인덱스 확인/생성 중..."):
            success, message = rag_service.create_index_if_not_exists()
            
            if success:
                st.success(message)
            else:
                st.error(message)

with col_idx2:
    st.subheader("문서 업로드 (Upsert)")
    st.caption("docs/ 폴더의 모든 문서를 벡터화하여 업로드합니다.")
    
    if st.button("📤 문서 인덱싱", use_container_width=True):
        if not status["openai_available"]:
            st.error("OpenAI API 키가 필요합니다.")
        elif not docs_files:
            st.error("docs/ 폴더에 문서가 없습니다.")
        else:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(pct):
                progress_bar.progress(pct)
                status_text.text(f"진행률: {pct}%")
            
            with st.spinner("문서 인덱싱 중..."):
                success, message, chunk_count = rag_service.upsert_documents(update_progress)
                
                progress_bar.progress(100)
                status_text.empty()
                
                if success:
                    st.success(message)
                    st.balloons()
                else:
                    st.error(message)

st.markdown("---")

# === 폴백 모드 안내 ===
st.header("ℹ️ 폴백 모드 안내")

with st.expander("API 키 없이 사용하기"):
    st.markdown("""
    ### 로컬 검색 모드
    
    OpenAI 또는 Pinecone API 키가 없어도 기본적인 검색 기능을 사용할 수 있습니다.
    
    **제한사항:**
    - 의미 기반 검색 대신 키워드 기반 검색
    - LLM 답변 대신 검색 결과 나열
    - 검색 정확도 저하 가능
    
    **권장사항:**
    - 최적의 성능을 위해 API 키 설정 권장
    - OpenAI: 임베딩 + 답변 생성
    - Pinecone: 벡터 검색
    
    ### 환경변수 설정
    
    `.env` 파일을 생성하고 다음 내용을 추가하세요:
    
    ```
    OPENAI_API_KEY=your_openai_api_key
    PINECONE_API_KEY=your_pinecone_api_key
    PINECONE_INDEX_NAME=accident-analysis-docs
    ```
    """)

st.markdown("---")

# === 문서 추가 가이드 ===
st.header("📝 문서 추가 가이드")

with st.expander("새 문서 추가하기"):
    st.markdown(f"""
    ### 문서 위치
    
    `{docs_dir}` 폴더에 마크다운(.md) 파일을 추가하세요.
    
    ### 문서 형식
    
    - 파일 형식: 마크다운 (.md)
    - 인코딩: UTF-8
    - 권장 구조: 섹션 제목에 `##` 사용
    
    ### 예시
    
    ```markdown
    # 문서 제목
    
    ## 섹션 1
    
    내용...
    
    ## 섹션 2
    
    내용...
    ```
    
    ### 필수 문서
    
    다음 문서들이 포함되어야 합니다:
    
    1. `사고처리_체크리스트.md`
    2. `증거수집_가이드.md`
    3. `과실비율_시나리오_요약.md`
    4. `관련법규_의무후보_요약.md`
    5. `보험사기_의심신호_가이드.md`
    
    ### 인덱싱
    
    문서 추가 후 반드시 **문서 인덱싱** 버튼을 클릭하여 
    Pinecone에 업로드해주세요.
    """)

# 사이드바
st.sidebar.markdown("---")
st.sidebar.markdown("### 🏠 네비게이션")

if st.sidebar.button("Home으로 이동"):
    st.switch_page("app.py")

if st.sidebar.button("RAG Q&A로 이동"):
    st.switch_page("pages/3_RAG_QA.py")
