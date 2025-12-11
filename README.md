# 교통사고 영상 기반 사고 분석 도구 (MVP)

블랙박스 영상을 업로드하면 핵심 장면 추출, 사실관계 정리, 분쟁 위험도 및 과실 비율 예상 범위를 출처 기반으로 제공하는 참고용 분석 도구입니다.

> ⚠️ **중요**: 본 도구의 모든 분석 결과는 **참고용**이며, 법적 판단이나 확정적 결론이 아닙니다. 실제 사고 처리 시 반드시 전문가(보험사, 변호사, 경찰 등)와 상담하세요.

---

## 주요 기능

| # | 기능 | 설명 |
|---|------|------|
| A | **영상 확인** | 충돌/급격 변화 후보 구간 탐지, 타임라인 및 키프레임 제공 |
| B | **분쟁 위험도** | ML 기반 분쟁 위험도(낮/중/높) 참고 지표 |
| C | **관련 법규 조항 살펴보기** | 탐지된 상황에 대해 관련 법규/의무 후보를 출처와 함께 제공 |
| D | **보험 사기 의심 지표** | ML 기반 Fraud Risk Indicator (참고용, 확정 아님) |
| E | **과실 비율 예상 범위** | 시나리오 기반 과실 비율 범위 + 확인 요소 + 출처 |

---

## 실행 방법

### 1. 환경 설정

```bash
# 저장소 클론 후 디렉토리 이동
cd law_tool

# 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. 환경변수 설정

```bash
# .env.example을 복사하여 .env 생성
cp .env.example .env

# .env 파일을 열어 API 키 입력
# OPENAI_API_KEY=sk-...
# PINECONE_API_KEY=...
```

### 3. 애플리케이션 실행

```bash
streamlit run app.py
```

브라우저에서 `http://localhost:8501` 접속

---

## 페이지 구성

1. **Home/Upload**: 영상 업로드 + 사고 상황 폼 입력 + 분석 실행
2. **Report**: 분석 결과 리포트 (이벤트 요약, 타임라인, 키프레임, 분쟁 위험도, 사기 의심 지표, 관련 법규, 과실 비율 예상)
3. **RAG Q&A**: 문서 기반 질의응답 (Pinecone + OpenAI)
4. **Admin Docs**: 문서 관리 및 벡터 인덱스 업데이트

---

## 환경변수 설명

| 변수명 | 필수 | 설명 |
|--------|------|------|
| `OPENAI_API_KEY` | 권장 | OpenAI API 키 (없으면 템플릿 기반 요약) |
| `PINECONE_API_KEY` | 권장 | Pinecone API 키 (없으면 로컬 검색 fallback) |
| `PINECONE_INDEX_NAME` | 권장 | Pinecone 인덱스 이름 |
| `PINECONE_CLOUD` | 선택 | Pinecone 클라우드 (기본: aws) |
| `PINECONE_REGION` | 선택 | Pinecone 리전 (기본: us-east-1) |

---

## 데모 시나리오

### 샘플 영상 테스트

1. **Home/Upload** 페이지에서 블랙박스 영상(.mp4, .avi 등) 업로드
2. 사고 상황 폼 작성:
   - 시간대: 주간
   - 날씨: 맑음
   - 교차로 여부: 아니오
   - 충돌 형태: 추돌
3. "분석 시작" 버튼 클릭
4. **Report** 페이지에서 결과 확인:
   - 이벤트 타임라인 (예: 12.3초에 충돌 후보 탐지)
   - 키프레임 썸네일
   - 분쟁 위험도: "중 (확률 65%, 불확실성 ±15%)"
   - Fraud Risk: "낮음 (확률 12%)"
   - 관련 법규 후보: 도로교통법 제○조 (출처 포함)
   - 과실 비율 예상 범위: "A 70~80% : B 20~30% (확인 필요)"
5. PDF 다운로드

---

## 제한사항 및 주의사항

1. **참고용 분석**: 모든 결과는 법적 효력이 없는 참고 자료입니다
2. **확정 표현 금지**: "위반이다", "사기다" 등의 확정 표현 대신 "의심", "가능성", "추정" 표현 사용
3. **데모 데이터**: 학습 데이터가 없는 경우 synthetic 데이터로 학습된 모델 사용 (데모용)
4. **API 의존성**: OpenAI/Pinecone 키가 없으면 일부 기능 제한 (로컬 fallback 동작)
5. **개인정보**: 영상에 번호판, 얼굴 등 민감정보가 포함될 수 있으니 주의

---

## 프로젝트 구조

```
law_tool/
├── app.py                    # Streamlit 메인 앱
├── pages/
│   ├── 1_Home_Upload.py      # 영상 업로드 + 폼 입력
│   ├── 2_Report.py           # 분석 결과 리포트
│   ├── 3_RAG_QA.py           # RAG 기반 Q&A
│   └── 4_Admin_Docs.py       # 문서 관리
├── services/
│   ├── video_analyzer.py     # OpenCV 영상 분석
│   ├── dispute_model.py      # 분쟁 위험도 ML 모델
│   ├── fraud_model.py        # 사기 의심 ML 모델
│   ├── fault_ratio.py        # 과실 비율 추정
│   ├── rag_pinecone.py       # RAG + Pinecone
│   └── report_generator.py   # PDF 리포트 생성
├── utils/
│   ├── io_utils.py           # 파일 I/O 유틸리티
│   ├── feature_utils.py      # 특성 추출 유틸리티
│   └── constants.py          # 상수 정의
├── docs/                     # RAG용 문서
├── data/                     # 학습 데이터
├── models/                   # 저장된 ML 모델
├── outputs/                  # 세션별 출력
├── tests/                    # 테스트 코드
├── requirements.txt
├── .env.example
└── README.md
```

---

## 라이선스

MIT License

---

## 문의

본 도구는 교육/연구 목적의 MVP입니다. 실제 법적 분쟁에는 전문가 상담을 권장합니다.
