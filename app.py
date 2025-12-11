"""
교통사고 영상 기반 사고 분석 도구 - 메인 애플리케이션

이 도구는 블랙박스 영상을 분석하여 참고용 정보를 제공합니다.
모든 결과는 법적 효력이 없으며, 전문가 상담을 권장합니다.
"""

import streamlit as st
from pathlib import Path
import os
from dotenv import load_dotenv

# 환경변수 로드
load_dotenv()

# 페이지 설정
st.set_page_config(
    page_title="교통사고 영상 분석 도구",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 세션 상태 초기화
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "form_data" not in st.session_state:
    st.session_state.form_data = None
if "video_path" not in st.session_state:
    st.session_state.video_path = None

# 출력 디렉토리 생성
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# 메인 페이지 콘텐츠
st.title("🚗 교통사고 영상 기반 사고 분석 도구")

st.markdown("""
## 서비스 소개

사고 후 블랙박스 영상은 있지만, 비전문가가 **핵심 장면 추출 + 사실관계 정리 + 
필요한 절차/서류 확인 + 분쟁 위험 파악**을 빠르게 하기 어렵습니다.

본 서비스는 영상을 요약하고, 참고용 위험 지표와 관련 자료(법규 후보/가이드라인)를 
**출처 기반**으로 정리해 드립니다.

---

### ⚠️ 중요 안내

- 본 도구의 모든 분석 결과는 **참고용**입니다.
- 법적 판단이나 확정적 결론이 **아닙니다**.
- 실제 사고 처리 시 반드시 **전문가**(보험사, 변호사, 경찰 등)와 상담하세요.
- "위반이다", "사기다" 등의 **확정 표현을 사용하지 않습니다**.
- 결과는 "의심", "가능성", "추정", "범위" 등으로 표현됩니다.

---

### 주요 기능

| 기능 | 설명 |
|------|------|
| **A. 영상 확인** | 충돌/급격 변화 후보 구간 탐지, 타임라인 및 키프레임 제공 |
| **B. 분쟁 위험도** | ML 기반 분쟁 위험도(낮/중/높) 참고 지표 |
| **C. 관련 법규 조항** | 탐지된 상황에 대해 관련 법규/의무 후보를 출처와 함께 제공 |
| **D. 보험 사기 의심** | ML 기반 Fraud Risk Indicator (참고용, 확정 아님) |
| **E. 과실 비율 예상** | 시나리오 기반 과실 비율 범위 + 확인 요소 + 출처 |

---

### 사용 방법

1. **왼쪽 사이드바**에서 페이지를 선택하세요.
2. **Home/Upload**: 영상 업로드 및 사고 상황 입력
3. **Report**: 분석 결과 확인 및 PDF 다운로드
4. **RAG Q&A**: 문서 기반 질의응답
5. **Admin Docs**: 문서 관리 및 인덱싱

---
""")

# 환경변수 상태 체크
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔧 시스템 상태")

openai_key = os.getenv("OPENAI_API_KEY")
pinecone_key = os.getenv("PINECONE_API_KEY")

if openai_key:
    st.sidebar.success("✅ OpenAI API 연결됨")
else:
    st.sidebar.warning("⚠️ OpenAI API 키 없음 (템플릿 모드)")

if pinecone_key:
    st.sidebar.success("✅ Pinecone API 연결됨")
else:
    st.sidebar.warning("⚠️ Pinecone API 키 없음 (로컬 검색 모드)")

st.sidebar.markdown("---")
st.sidebar.markdown("""
<small>
📌 본 도구는 교육/연구 목적의 MVP입니다.<br>
실제 법적 분쟁에는 전문가 상담을 권장합니다.
</small>
""", unsafe_allow_html=True)
