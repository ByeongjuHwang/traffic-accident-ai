"""
Report 페이지

분석 결과 리포트 표시 및 PDF 다운로드
"""

import streamlit as st
from pathlib import Path
import sys
from datetime import datetime

# 프로젝트 루트를 path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.constants import SAFETY_DISCLAIMER, EVENT_TYPES, RISK_LEVELS
from services.report_generator import generate_pdf_report

st.set_page_config(
    page_title="분석 리포트 - 교통사고 분석",
    page_icon="📄",
    layout="wide"
)

st.title("📄 분석 결과 리포트")

# 면책 조항
st.markdown(SAFETY_DISCLAIMER)

# 분석 결과 확인
if not st.session_state.get("analysis_result"):
    st.warning("⚠️ 분석 결과가 없습니다. 먼저 영상을 업로드하고 분석을 실행해주세요.")
    
    if st.button("📤 영상 업로드 페이지로 이동"):
        st.switch_page("pages/1_Home_Upload.py")
    
    st.stop()

result = st.session_state.analysis_result
form_data = result.get("form_data", {})
video_result = result.get("video_result", {})
dispute_result = result.get("dispute_result", {})
fraud_result = result.get("fraud_result", {})
fault_result = result.get("fault_result", {})
law_candidates = result.get("law_candidates", [])

# === 1. 사건 개요 ===
st.header("1. 사건 개요")

col1, col2 = st.columns(2)

with col1:
    st.markdown(f"""
    | 항목 | 내용 |
    |------|------|
    | 시간대 | {form_data.get('time_of_day', '-')} |
    | 날씨 | {form_data.get('weather', '-')} |
    | 교차로 여부 | {form_data.get('intersection', '-')} |
    | 도로 종류 | {form_data.get('road_type', '-')} |
    """)

with col2:
    st.markdown(f"""
    | 항목 | 내용 |
    |------|------|
    | 충돌 형태 | {form_data.get('collision_type', '-')} |
    | 속도대 | {form_data.get('speed_range', '-')} |
    | 차선 변경 | {form_data.get('lane_change', '-')} |
    """)

if form_data.get('additional_notes'):
    st.info(f"📝 추가 메모: {form_data.get('additional_notes')}")

st.markdown("---")

# === 2. 영상 이벤트 요약 ===
st.header("2. 영상 이벤트 요약")

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.metric("영상 길이", f"{video_result.get('duration_sec', 0):.1f}초")

with col_b:
    st.metric("샘플링 FPS", f"{video_result.get('fps_sampled', 3)} fps")

with col_c:
    st.metric("탐지된 이벤트", f"{len(video_result.get('events', []))}개")

st.markdown("---")

# === 3. 타임라인 표 ===
st.header("3. 이벤트 타임라인")

events = video_result.get("events", [])

if events:
    # 테이블로 표시
    event_data = []
    for event in events:
        event_type = event.get("type", "unknown")
        event_info = EVENT_TYPES.get(event_type, {})
        
        event_data.append({
            "시간(초)": f"{event.get('t', 0):.1f}",
            "이벤트 타입": event_info.get("label", event_type),
            "점수": f"{event.get('score', 0):.2f}",
            "설명": event.get("note", "")
        })
    
    st.table(event_data)
else:
    st.info("탐지된 이벤트가 없습니다.")

st.markdown("---")

# === 4. 키프레임 썸네일 ===
st.header("4. 키프레임 캡처")

keyframes = video_result.get("keyframes", [])

if keyframes:
    for kf in keyframes:
        t = kf.get("t", 0)
        paths = kf.get("paths", [])
        
        st.subheader(f"⏱️ {t:.1f}초")
        
        cols = st.columns(len(paths) if paths else 1)
        
        for i, path in enumerate(paths):
            if Path(path).exists():
                with cols[i]:
                    st.image(path, caption=f"t={t:.1f}초 (offset {i-1:+d}s)")
            else:
                with cols[i]:
                    st.warning(f"이미지 없음: {path}")
else:
    st.info("키프레임이 추출되지 않았습니다.")

st.markdown("---")

# === 5. 분쟁 위험도 ===
st.header("5. 분쟁 위험도")

col_d1, col_d2, col_d3 = st.columns(3)

with col_d1:
    risk_emoji = dispute_result.get("emoji", "")
    risk_label = dispute_result.get("risk_label", "")
    st.metric("위험도 수준", f"{risk_emoji} {risk_label}")

with col_d2:
    prob = dispute_result.get("probability", 0) * 100
    st.metric("확률", f"{prob:.0f}%")

with col_d3:
    uncertainty = dispute_result.get("uncertainty", 0) * 100
    st.metric("불확실성", f"±{uncertainty:.0f}%")

st.markdown(dispute_result.get("message", ""))

# 확률 분포 시각화
probs = dispute_result.get("probabilities", {})
if probs:
    st.bar_chart({
        "낮음": probs.get("low", 0),
        "중간": probs.get("medium", 0),
        "높음": probs.get("high", 0)
    })

st.markdown("---")

# === 6. Fraud Risk Indicator ===
st.header("6.보험 사기 의심 신호 지표")

st.warning("⚠️ 이 지표는 **참고용**이며, 사기 여부를 판단하지 않습니다.")

col_f1, col_f2, col_f3 = st.columns(3)

with col_f1:
    fraud_emoji = fraud_result.get("emoji", "")
    fraud_label = fraud_result.get("risk_label", "")
    st.metric("의심 신호 수준", f"{fraud_emoji} {fraud_label}")

with col_f2:
    fraud_prob = fraud_result.get("probability", 0) * 100
    st.metric("참고 확률", f"{fraud_prob:.0f}%")

with col_f3:
    fraud_unc = fraud_result.get("uncertainty", 0) * 100
    st.metric("불확실성", f"±{fraud_unc:.0f}%")

st.markdown(fraud_result.get("message", ""))

# 추가 확인 포인트
check_points = fraud_result.get("check_points", [])
if check_points:
    st.subheader("📋 추가 확인 포인트")
    for point in check_points:
        st.markdown(f"- {point}")

st.markdown("---")

# === 7. 관련 법규/의무 후보 ===
st.header("7. 관련 법규/의무 후보")

if law_candidates:
    for i, candidate in enumerate(law_candidates[:5], 1):
        source = candidate.get("source", "출처 미상")
        content = candidate.get("content", "")
        score = candidate.get("score", 0)
        
        with st.expander(f"📜 {source} (관련도: {score:.2f})"):
            st.markdown(content[:500] + "..." if len(content) > 500 else content)
            st.caption(f"출처: {source}")
else:
    st.info("관련 법규 후보를 찾지 못했습니다. RAG 인덱스를 구축하거나 docs/ 폴더에 문서를 추가해주세요.")

st.markdown("---")

# === 8. 과실비율 추정 ===
st.header("8. 과실비율 추정")

st.warning("⚠️ 아래 비율은 **추정치**이며, 확정된 비율이 아닙니다.")

scenario_name = fault_result.get("scenario_name", "")
description = fault_result.get("description", "")

st.subheader(f"📌 추정 시나리오: {scenario_name}")
st.markdown(description)

# 비율 값
ratio_range = fault_result.get("ratio_range", {})

# 특정 과실 비율 값 표시
party_a_value = ratio_range.get("party_a_value", 0)
party_b_value = ratio_range.get("party_b_value", 0)
party_a_label = ratio_range.get("party_a_label", "A")
party_b_label = ratio_range.get("party_b_label", "B")

col_r1, col_r2 = st.columns(2)

with col_r1:
    st.metric(label=party_a_label, value=f"{party_a_value}%")

with col_r2:
    st.metric(label=party_b_label, value=f"{party_b_value}%")

# 시각적 비율 바 표시
st.markdown(f"""
<div style="display: flex; width: 100%; height: 40px; border-radius: 5px; overflow: hidden; margin: 10px 0;">
    <div style="width: {party_a_value}%; background-color: #ff6b6b; display: flex; align-items: center; justify-content: center; color: white; font-weight: bold;">
        {party_a_label}: {party_a_value}%
    </div>
    <div style="width: {party_b_value}%; background-color: #4ecdc4; display: flex; align-items: center; justify-content: center; color: white; font-weight: bold;">
        {party_b_label}: {party_b_value}%
    </div>
</div>
""", unsafe_allow_html=True)

if ratio_range.get("note"):
    st.caption(ratio_range.get("note"))

# 확인 요소
fault_check_points = fault_result.get("check_points", [])
if fault_check_points:
    st.subheader("🔍 적용 전 확인 요소")
    for point in fault_check_points:
        st.markdown(f"- {point}")

# 출처
sources = fault_result.get("sources", [])
if sources:
    st.subheader("📚 출처")
    for source in sources:
        st.caption(f"• {source}")

st.markdown(fault_result.get("message", ""))

st.markdown("---")

# === PDF 다운로드 ===
st.header("📥 리포트 다운로드")

try:
    # 법규 후보를 딕셔너리 형태로 변환
    law_candidates_formatted = [
        {
            "title": c.get("source", "관련 법규"),
            "content": c.get("content", ""),
            "source": c.get("source", "")
        }
        for c in law_candidates
    ]
    
    pdf_bytes = generate_pdf_report(
        form_data,
        video_result,
        dispute_result,
        fraud_result,
        fault_result,
        law_candidates_formatted
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    st.download_button(
        label="📄 PDF 리포트 다운로드",
        data=pdf_bytes,
        file_name=f"accident_report_{timestamp}.pdf",
        mime="application/pdf",
        use_container_width=True
    )
    
    st.success("PDF 리포트가 준비되었습니다. 위 버튼을 클릭하여 다운로드하세요.")

except Exception as e:
    st.error(f"PDF 생성 중 오류가 발생했습니다: {str(e)}")
    st.info("reportlab 라이브러리가 설치되어 있는지 확인해주세요.")

st.markdown("---")

# 새로운 분석
if st.button("🔄 새로운 분석 시작"):
    st.session_state.analysis_result = None
    st.session_state.form_data = None
    st.session_state.video_path = None
    st.switch_page("pages/1_Home_Upload.py")
