"""
상수 정의 모듈

시스템 전반에서 사용되는 상수, 레이블, 메시지 등을 정의합니다.
"""

# ===== 분석 관련 상수 =====

# 영상 분석 설정
VIDEO_SAMPLE_FPS = 3  # 샘플링 FPS
DIFF_SMOOTHING_WINDOW = 5  # 차이 시계열 스무딩 윈도우
PEAK_TOP_K = 10  # 상위 K개 피크 선택
PEAK_THRESHOLD_RATIO = 0.5  # 피크 임계치 (최대값 대비 비율)
KEYFRAME_OFFSET_SEC = 2  # 키프레임 전후 오프셋 (초)

# ML 모델 설정
RANDOM_STATE = 42
N_ESTIMATORS = 100
SYNTHETIC_DATA_SIZE = 1000

# ===== UI 레이블 =====

# 시간대
TIME_OF_DAY_OPTIONS = ["주간", "야간", "새벽/저녁(어스름)"]

# 날씨
WEATHER_OPTIONS = ["맑음", "흐림", "비", "눈", "안개", "기타"]

# 교차로 여부
INTERSECTION_OPTIONS = ["교차로 아님", "신호 교차로", "비신호 교차로", "회전교차로"]

# 도로 종류
ROAD_TYPE_OPTIONS = ["일반도로", "고속도로", "자동차전용도로", "이면도로", "주차장/사유지", "기타"]

# 충돌 형태
COLLISION_TYPE_OPTIONS = [
    "추돌(후방 충돌)",
    "정면 충돌",
    "측면 충돌(T-bone)",
    "접촉(사이드 스와이프)",
    "후진 충돌",
    "끼어들기 관련",
    "차선 변경 관련",
    "회전(좌/우회전) 관련",
    "보행자/자전거 관련",
    "단독 사고",
    "기타/불명확"
]

# 속도대
SPEED_RANGE_OPTIONS = ["정지/서행(~20km/h)", "저속(20~40km/h)", "중속(40~60km/h)", 
                        "고속(60~80km/h)", "초고속(80km/h~)", "불명확"]

# 차선변경 의심 여부
LANE_CHANGE_OPTIONS = ["차선 변경 없음", "내 차량 차선 변경", "상대 차량 차선 변경 의심", "불명확"]

# ===== 위험도 레벨 =====

RISK_LEVELS = {
    "low": {"label": "낮음", "color": "green", "emoji": "🟢"},
    "medium": {"label": "중간", "color": "orange", "emoji": "🟡"},
    "high": {"label": "높음", "color": "red", "emoji": "🔴"}
}

# ===== 이벤트 타입 =====

EVENT_TYPES = {
    "collision_candidate": {
        "label": "충돌/급격 변화 후보",
        "description": "프레임 간 급격한 변화가 감지된 구간",
        "color": "red"
    },
    "sudden_stop": {
        "label": "급감속/정지 의심",
        "description": "지속적인 변화량 감소로 급정지 의심",
        "color": "orange"
    },
    "motion_anomaly": {
        "label": "움직임 이상",
        "description": "비정상적인 움직임 패턴 감지",
        "color": "yellow"
    }
}

# ===== 안전 메시지 (확정 표현 금지) =====

SAFETY_DISCLAIMER = """
⚠️ **중요 안내**
- 본 분석 결과는 **참고용**이며, 법적 판단이나 확정적 결론이 아닙니다.
- "위반", "사기", "확정" 등의 단정적 표현은 사용되지 않습니다.
- 모든 결과는 "의심", "가능성", "추정", "범위" 등으로 표현됩니다.
- 실제 사고 처리 시 반드시 전문가(보험사, 변호사, 경찰 등)와 상담하세요.
"""

PRIVACY_NOTICE = """
🔒 **개인정보 안내**
- 영상에 번호판, 얼굴 등 민감정보가 포함될 수 있습니다.
- 업로드된 영상은 분석 목적으로만 사용됩니다.
"""

DEMO_DATA_NOTICE = """
📊 **데모 데이터 안내**
- 학습 데이터가 제공되지 않아 synthetic 데이터로 학습된 모델을 사용합니다.
- 실제 활용 시 충분한 학습 데이터로 재학습이 필요합니다.
"""

# ===== 과실 비율 시나리오 =====

FAULT_SCENARIOS = {
    "rear_end": {
        "name": "추돌 사고",
        "base_ratio": {"front": 10, "rear": 90},
        "party_labels": {"front": "전방 차량", "rear": "후방 차량"},
        "description": "후방 차량이 전방 차량을 추돌",
        "check_points": ["급정거 여부", "안전거리 유지", "브레이크등 작동", "도로 상황"]
    },
    "lane_change": {
        "name": "차선 변경 사고",
        "base_ratio": {"changer": 85, "straight": 15},
        "party_labels": {"changer": "차선 변경 차량", "straight": "직진 차량"},
        "description": "차선 변경 중 발생한 사고",
        "check_points": ["방향지시등 사용", "안전 확인", "차선 변경 완료 시점", "속도"]
    },
    "intersection_signal": {
        "name": "교차로 신호 사고",
        "base_ratio": {"signal_violator": 90, "signal_follower": 10},
        "party_labels": {"signal_violator": "신호 위반 차량", "signal_follower": "신호 준수 차량"},
        "description": "교차로에서 신호 관련 사고",
        "check_points": ["신호 상태", "정지선 위치", "교차로 진입 시점", "황색신호 시 위치"]
    },
    "intersection_no_signal": {
        "name": "비신호 교차로 사고",
        "base_ratio": {"narrow_road": 60, "wide_road": 40},
        "party_labels": {"narrow_road": "좁은 도로 차량", "wide_road": "넓은 도로 차량"},
        "check_points": ["우선도로 여부", "선진입 여부", "서행/일시정지", "폭 넓은 도로"]
    },
    "reverse": {
        "name": "후진 사고",
        "base_ratio": {"reverse": 85, "other": 15},
        "party_labels": {"reverse": "후진 차량", "other": "상대 차량"},
        "description": "후진 중 발생한 사고",
        "check_points": ["후방 확인", "경적 사용", "후진 속도", "주차장/도로 구분"]
    },
    "turn": {
        "name": "회전(좌/우회전) 사고",
        "base_ratio": {"turner": 70, "straight": 30},
        "party_labels": {"turner": "회전 차량", "straight": "직진 차량"},
        "description": "좌회전 또는 우회전 중 발생한 사고",
        "check_points": ["신호 상태", "방향지시등", "보행자 확인", "대향차 확인"]
    }
}

# ===== 문서 경로 =====

DOCS_DIR = "docs"
DOCS_FILES = [
    "사고처리_체크리스트.md",
    "증거수집_가이드.md",
    "과실비율_시나리오_요약.md",
    "관련법규_의무후보_요약.md",
    "보험사기_의심신호_가이드.md"
]

# ===== 모델 경로 =====

MODELS_DIR = "models"
DISPUTE_MODEL_PATH = "models/dispute_rf.joblib"
FRAUD_MODEL_PATH = "models/fraud_rf.joblib"

# ===== Chunking 설정 =====

CHUNK_SIZE_MIN = 400
CHUNK_SIZE_MAX = 800
CHUNK_OVERLAP = 50

# ===== Embedding 설정 =====

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

# ===== Pinecone 설정 =====

PINECONE_TOP_K = 5
PINECONE_METRIC = "cosine"
