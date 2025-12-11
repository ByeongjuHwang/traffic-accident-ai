"""
RAG Q&A 페이지

문서 기반 질의응답 (Pinecone + OpenAI)
"""

import streamlit as st
from pathlib import Path
import sys

# 프로젝트 루트를 path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.constants import SAFETY_DISCLAIMER
from services.rag_pinecone import get_rag_service, generate_rag_answer

st.set_page_config(
    page_title="RAG Q&A - 교통사고 분석",
    page_icon="💬",
    layout="wide"
)

st.title("💬 문서 기반 질의응답 (RAG)")

st.markdown("""
교통사고 관련 문서를 기반으로 질문에 답변합니다.
답변은 항상 **출처**와 함께 제공되며, 확정적 표현 대신 참고 정보로 제공됩니다.
""")

st.markdown(SAFETY_DISCLAIMER)

# RAG 서비스 상태 확인
rag_service = get_rag_service()
status = rag_service.get_status()

# 상태 표시
col1, col2, col3 = st.columns(3)

with col1:
    if status["openai_available"]:
        st.success("✅ OpenAI 연결됨")
    else:
        st.warning("⚠️ OpenAI 미연결 (템플릿 모드)")

with col2:
    if status["pinecone_available"]:
        st.success("✅ Pinecone 연결됨")
    else:
        st.warning("⚠️ Pinecone 미연결 (로컬 검색)")

with col3:
    mode_label = "전체 기능" if status["mode"] == "full" else "폴백 모드"
    st.info(f"📊 모드: {mode_label}")

st.markdown("---")

# 예시 질문들
st.subheader("📝 예시 질문")

example_questions = [
    "교통사고 발생 후 해야 할 일은 무엇인가요?",
    "블랙박스 영상은 어떻게 보관해야 하나요?",
    "추돌 사고의 일반적인 과실 비율은 어떻게 되나요?",
    "차선 변경 사고에서 확인해야 할 사항은?",
    "보험 사기 의심 시 확인할 점은?"
]

cols = st.columns(len(example_questions))
for i, q in enumerate(example_questions):
    if cols[i % len(cols)].button(q[:15] + "...", key=f"example_{i}"):
        st.session_state.rag_query = q

st.markdown("---")

# 질문 입력
st.subheader("🔍 질문하기")

query = st.text_input(
    "질문을 입력하세요",
    value=st.session_state.get("rag_query", ""),
    placeholder="예: 교통사고 발생 후 해야 할 일은 무엇인가요?",
    key="query_input"
)

# 검색 설정
with st.expander("⚙️ 검색 설정"):
    top_k = st.slider("검색 결과 수", min_value=1, max_value=10, value=5)

if st.button("🔍 검색 및 답변 생성", use_container_width=True):
    if not query.strip():
        st.error("질문을 입력해주세요.")
    else:
        with st.spinner("관련 문서 검색 및 답변 생성 중..."):
            try:
                # RAG 검색 및 답변 생성
                contexts = rag_service.search(query, top_k)
                answer = rag_service.generate_answer(query, contexts)
                
                # 답변 표시
                st.markdown("---")
                st.subheader("💡 답변")
                st.markdown(answer)
                
                # 출처 표시
                st.markdown("---")
                st.subheader("📚 참고 출처")
                
                if contexts:
                    for i, ctx in enumerate(contexts, 1):
                        source = ctx.get("source", "출처 미상")
                        score = ctx.get("score", 0)
                        content = ctx.get("content", "")
                        
                        with st.expander(f"{i}. {source} (관련도: {score:.2f})"):
                            st.markdown(content[:1000] + "..." if len(content) > 1000 else content)
                else:
                    st.info("관련 문서를 찾지 못했습니다.")
                
                # 세션에 저장
                st.session_state.last_rag_query = query
                st.session_state.last_rag_answer = answer
                st.session_state.last_rag_contexts = contexts
                
            except Exception as e:
                st.error(f"오류가 발생했습니다: {str(e)}")
                st.info("Admin Docs 페이지에서 문서 인덱싱을 먼저 수행해주세요.")

# 이전 답변 표시
if st.session_state.get("last_rag_answer") and not st.session_state.get("query_input"):
    st.markdown("---")
    st.subheader("📌 이전 검색 결과")
    
    st.markdown(f"**질문:** {st.session_state.get('last_rag_query', '')}")
    st.markdown(st.session_state.get("last_rag_answer", ""))

st.markdown("---")

# 도움말
with st.expander("ℹ️ 사용 안내"):
    st.markdown("""
    ### RAG Q&A 사용 방법
    
    1. **질문 입력**: 교통사고 관련 질문을 입력합니다.
    2. **검색**: docs/ 폴더의 문서에서 관련 내용을 검색합니다.
    3. **답변 생성**: 검색된 내용을 바탕으로 답변을 생성합니다.
    4. **출처 확인**: 답변의 근거가 된 문서와 섹션을 확인할 수 있습니다.
    
    ### 시스템 모드
    
    - **전체 기능**: OpenAI + Pinecone이 모두 연결된 경우
      - 벡터 검색으로 의미 기반 관련 문서 검색
      - LLM으로 자연스러운 답변 생성
    
    - **폴백 모드**: API 키가 없거나 연결 실패 시
      - 키워드 기반 로컬 검색
      - 템플릿 기반 답변 (검색 결과 나열)
    
    ### 문서 관리
    
    - **Admin Docs** 페이지에서 문서를 추가하고 인덱싱할 수 있습니다.
    - docs/ 폴더에 마크다운 파일을 추가하면 검색 대상이 됩니다.
    
    ### 주의사항
    
    - 모든 답변은 **참고용**입니다.
    - 법적 판단이나 확정적 결론이 아닙니다.
    - 반드시 전문가와 상담하세요.
    """)

# 상태 확인 링크
st.sidebar.markdown("---")
st.sidebar.markdown("### 📁 문서 관리")
if st.sidebar.button("Admin Docs 페이지로 이동"):
    st.switch_page("pages/4_Admin_Docs.py")
