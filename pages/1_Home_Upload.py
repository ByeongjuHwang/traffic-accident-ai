"""
Home/Upload 페이지

영상 업로드 + 사고 상황 폼 입력 + 분석 실행
"""

import streamlit as st
from pathlib import Path
import sys
import time

# 프로젝트 루트를 path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.constants import (
    TIME_OF_DAY_OPTIONS, WEATHER_OPTIONS, INTERSECTION_OPTIONS,
    ROAD_TYPE_OPTIONS, COLLISION_TYPE_OPTIONS, SPEED_RANGE_OPTIONS,
    LANE_CHANGE_OPTIONS, PRIVACY_NOTICE, SAFETY_DISCLAIMER
)
from utils.io_utils import create_session_dir, save_uploaded_video, save_json
from services.video_analyzer import analyze_video
from services.dispute_model import predict_dispute_risk
from services.fraud_model import predict_fraud_risk
from services.fault_ratio import estimate_fault_ratio
from services.rag_pinecone import search_documents

st.set_page_config(
    page_title="영상 업로드 - 교통사고 분석",
    page_icon="📤",
    layout="wide"
)

st.title("📤 영상 업로드 및 사고 상황 입력")

st.markdown(SAFETY_DISCLAIMER)

# 개인정보 안내
st.info(PRIVACY_NOTICE)

# 두 컬럼 레이아웃
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🎬 영상 업로드")
    
    uploaded_file = st.file_uploader(
        "블랙박스 영상을 업로드하세요",
        type=["mp4", "avi", "mov", "mkv"],
        help="지원 형식: MP4, AVI, MOV, MKV"
    )
    
    if uploaded_file:
        st.success(f"✅ 파일 업로드됨: {uploaded_file.name}")
        st.video(uploaded_file)

with col2:
    st.subheader("📋 사고 상황 입력")
    
    with st.form("accident_form"):
        # 시간대
        time_of_day = st.selectbox(
            "시간대",
            options=TIME_OF_DAY_OPTIONS,
            help="사고 발생 시간대"
        )
        
        # 날씨
        weather = st.selectbox(
            "날씨",
            options=WEATHER_OPTIONS,
            help="사고 당시 날씨 상태"
        )
        
        # 교차로 여부
        intersection = st.selectbox(
            "교차로 여부",
            options=INTERSECTION_OPTIONS,
            help="사고 발생 장소가 교차로인지 여부"
        )
        
        # 도로 종류
        road_type = st.selectbox(
            "도로 종류",
            options=ROAD_TYPE_OPTIONS,
            help="사고 발생 도로의 종류"
        )
        
        # 충돌 형태
        collision_type = st.selectbox(
            "충돌 형태 (추정)",
            options=COLLISION_TYPE_OPTIONS,
            help="사고의 충돌 형태 (알고 있는 경우)"
        )
        
        # 속도대
        speed_range = st.selectbox(
            "속도대 (추정)",
            options=SPEED_RANGE_OPTIONS,
            help="사고 당시 예상 속도"
        )
        
        # 차선변경 의심
        lane_change = st.selectbox(
            "차선 변경 여부",
            options=LANE_CHANGE_OPTIONS,
            help="차선 변경이 관련되었는지 여부"
        )
        
        # 추가 메모
        additional_notes = st.text_area(
            "추가 메모 (선택)",
            placeholder="사고 상황에 대한 추가 정보를 입력하세요...",
            help="분석에 참고할 추가 정보"
        )
        
        submitted = st.form_submit_button("🔍 분석 시작", use_container_width=True)

# 분석 실행
if submitted:
    if not uploaded_file:
        st.error("❌ 영상 파일을 먼저 업로드해주세요.")
    else:
        # 폼 데이터 저장
        form_data = {
            "time_of_day": time_of_day,
            "weather": weather,
            "intersection": intersection,
            "road_type": road_type,
            "collision_type": collision_type,
            "speed_range": speed_range,
            "lane_change": lane_change,
            "additional_notes": additional_notes
        }
        
        # 세션 디렉토리 생성
        session_dir = create_session_dir()
        
        # 진행률 표시
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # 1. 영상 저장
            status_text.text("영상 파일 저장 중...")
            progress_bar.progress(10)
            video_path = save_uploaded_video(uploaded_file, session_dir)
            
            # 2. 영상 분석
            status_text.text("영상 분석 중... (충돌/급격 변화 후보 탐지)")
            progress_bar.progress(20)
            
            def update_progress(pct):
                progress_bar.progress(20 + int(pct * 0.3))
            
            video_result = analyze_video(str(video_path), str(session_dir), update_progress)
            
            # 3. 분쟁 위험도 예측
            status_text.text("분쟁 위험도 분석 중...")
            progress_bar.progress(55)
            dispute_result = predict_dispute_risk(form_data, video_result)
            
            # 4. 사기 의심 지표 예측
            status_text.text("의심 신호 지표 분석 중...")
            progress_bar.progress(65)
            fraud_result = predict_fraud_risk(video_result)
            
            # 5. 과실 비율 추정
            status_text.text("과실 비율 예상 범위 산출 중...")
            progress_bar.progress(75)
            fault_result = estimate_fault_ratio(form_data, video_result)
            
            # 6. 관련 법규 검색
            status_text.text("관련 법규 후보 검색 중...")
            progress_bar.progress(85)
            
            # 검색 쿼리 구성
            search_query = f"{collision_type} {intersection} 관련 법규 의무"
            law_candidates = search_documents(search_query, top_k=5)
            
            # 7. 결과 저장
            status_text.text("결과 저장 중...")
            progress_bar.progress(95)
            
            analysis_result = {
                "form_data": form_data,
                "video_result": video_result,
                "dispute_result": dispute_result,
                "fraud_result": fraud_result,
                "fault_result": fault_result,
                "law_candidates": law_candidates,
                "session_dir": str(session_dir)
            }
            
            save_json(analysis_result, session_dir / "analysis_result.json")
            
            # 세션에 저장
            st.session_state.analysis_result = analysis_result
            st.session_state.form_data = form_data
            st.session_state.video_path = str(video_path)
            st.session_state.session_dir = str(session_dir)
            
            progress_bar.progress(100)
            status_text.text("✅ 분석 완료!")
            
            # 결과 미리보기
            st.success("🎉 분석이 완료되었습니다!")
            
            # 간단한 결과 요약
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.metric(
                    "탐지된 이벤트",
                    f"{len(video_result.get('events', []))}개"
                )
            
            with col_b:
                dispute_emoji = dispute_result.get("emoji", "")
                dispute_label = dispute_result.get("risk_label", "")
                st.metric(
                    "분쟁 위험도",
                    f"{dispute_emoji} {dispute_label}"
                )
            
            with col_c:
                fraud_emoji = fraud_result.get("emoji", "")
                fraud_label = fraud_result.get("risk_label", "")
                st.metric(
                    "의심 신호",
                    f"{fraud_emoji} {fraud_label}"
                )
            
            st.info("👉 상세 결과는 **Report** 페이지에서 확인하세요.")
            
            # Report 페이지로 이동 버튼
            if st.button("📄 Report 페이지로 이동"):
                st.switch_page("pages/2_Report.py")
        
        except Exception as e:
            progress_bar.progress(0)
            status_text.text("")
            st.error(f"❌ 분석 중 오류가 발생했습니다: {str(e)}")
            st.exception(e)

# 이전 분석 결과가 있는 경우
if st.session_state.get("analysis_result"):
    st.markdown("---")
    st.subheader("📊 이전 분석 결과")
    
    result = st.session_state.analysis_result
    
    col_x, col_y = st.columns(2)
    
    with col_x:
        st.write("**영상 정보:**")
        video_info = result.get("video_result", {})
        st.write(f"- 길이: {video_info.get('duration_sec', 0):.1f}초")
        st.write(f"- 이벤트: {len(video_info.get('events', []))}개")
    
    with col_y:
        st.write("**분석 결과:**")
        st.write(f"- 분쟁 위험도: {result.get('dispute_result', {}).get('risk_label', '-')}")
        st.write(f"- 의심 신호: {result.get('fraud_result', {}).get('risk_label', '-')}")
    
    if st.button("🔄 새로운 분석 시작"):
        st.session_state.analysis_result = None
        st.session_state.form_data = None
        st.session_state.video_path = None
        st.rerun()
