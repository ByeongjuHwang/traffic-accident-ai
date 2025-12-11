"""
특성 추출 유틸리티 모듈

폼 입력과 영상 분석 결과를 ML 모델 입력 특성으로 변환합니다.
"""

from typing import Dict, Any, List, Optional
import numpy as np

from utils.constants import (
    TIME_OF_DAY_OPTIONS, WEATHER_OPTIONS, INTERSECTION_OPTIONS,
    ROAD_TYPE_OPTIONS, COLLISION_TYPE_OPTIONS, SPEED_RANGE_OPTIONS,
    LANE_CHANGE_OPTIONS
)


def encode_categorical(value: str, options: List[str]) -> List[int]:
    """
    범주형 값을 원-핫 인코딩으로 변환
    
    Args:
        value: 범주형 값
        options: 가능한 옵션 리스트
    
    Returns:
        원-핫 인코딩된 리스트
    """
    encoding = [0] * len(options)
    if value in options:
        encoding[options.index(value)] = 1
    return encoding


def extract_video_features(video_result: Dict[str, Any]) -> Dict[str, float]:
    """
    영상 분석 결과에서 ML 모델용 특성 추출
    
    Args:
        video_result: video_analyzer의 분석 결과
    
    Returns:
        영상 기반 수치형 특성 딕셔너리
    """
    diff_series = video_result.get("diff_series", [])
    events = video_result.get("events", [])
    duration = video_result.get("duration_sec", 0)
    
    # 기본값
    features = {
        "duration_sec": duration,
        "num_events": len(events),
        "peak_max": 0.0,
        "peak_mean": 0.0,
        "peak_std": 0.0,
        "num_peaks": 0,
        "shock_index": 0.0,
        "event_density": 0.0,
        "diff_mean": 0.0,
        "diff_std": 0.0,
        "diff_max": 0.0
    }
    
    # diff_series 기반 특성
    if diff_series:
        diff_array = np.array(diff_series)
        features["diff_mean"] = float(np.mean(diff_array))
        features["diff_std"] = float(np.std(diff_array))
        features["diff_max"] = float(np.max(diff_array))
    
    # 이벤트 기반 특성
    if events:
        scores = [e.get("score", 0) for e in events]
        features["peak_max"] = float(max(scores)) if scores else 0.0
        features["peak_mean"] = float(np.mean(scores)) if scores else 0.0
        features["peak_std"] = float(np.std(scores)) if scores else 0.0
        features["num_peaks"] = len(events)
        
        # Shock index: 최대 피크 / 평균 (급격함 지표)
        if features["diff_mean"] > 0:
            features["shock_index"] = features["peak_max"] / features["diff_mean"]
        
        # 이벤트 밀도: 이벤트 수 / 영상 길이
        if duration > 0:
            features["event_density"] = len(events) / duration
    
    return features


def extract_form_features(form_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    폼 입력에서 ML 모델용 특성 추출
    
    Args:
        form_data: 사용자 입력 폼 데이터
    
    Returns:
        폼 기반 특성 딕셔너리 (수치형 + 인코딩된 범주형)
    """
    features = {}
    
    # 시간대 원-핫 인코딩
    time_of_day = form_data.get("time_of_day", "주간")
    for i, opt in enumerate(TIME_OF_DAY_OPTIONS):
        features[f"time_{i}"] = 1 if time_of_day == opt else 0
    
    # 날씨 원-핫 인코딩
    weather = form_data.get("weather", "맑음")
    for i, opt in enumerate(WEATHER_OPTIONS):
        features[f"weather_{i}"] = 1 if weather == opt else 0
    
    # 교차로 원-핫 인코딩
    intersection = form_data.get("intersection", "교차로 아님")
    for i, opt in enumerate(INTERSECTION_OPTIONS):
        features[f"intersection_{i}"] = 1 if intersection == opt else 0
    
    # 도로 종류 원-핫 인코딩
    road_type = form_data.get("road_type", "일반도로")
    for i, opt in enumerate(ROAD_TYPE_OPTIONS):
        features[f"road_{i}"] = 1 if road_type == opt else 0
    
    # 충돌 형태 원-핫 인코딩
    collision_type = form_data.get("collision_type", "기타/불명확")
    for i, opt in enumerate(COLLISION_TYPE_OPTIONS):
        features[f"collision_{i}"] = 1 if collision_type == opt else 0
    
    # 속도대 원-핫 인코딩
    speed_range = form_data.get("speed_range", "불명확")
    for i, opt in enumerate(SPEED_RANGE_OPTIONS):
        features[f"speed_{i}"] = 1 if speed_range == opt else 0
    
    # 차선변경 원-핫 인코딩
    lane_change = form_data.get("lane_change", "불명확")
    for i, opt in enumerate(LANE_CHANGE_OPTIONS):
        features[f"lane_{i}"] = 1 if lane_change == opt else 0
    
    return features


def combine_features(form_data: Dict[str, Any], video_result: Dict[str, Any]) -> np.ndarray:
    """
    폼 데이터와 영상 분석 결과를 결합하여 ML 모델 입력 특성 벡터 생성
    
    Args:
        form_data: 사용자 입력 폼 데이터
        video_result: video_analyzer의 분석 결과
    
    Returns:
        특성 벡터 (numpy array)
    """
    form_features = extract_form_features(form_data)
    video_features = extract_video_features(video_result)
    
    # 모든 특성을 하나의 딕셔너리로 합침
    all_features = {**form_features, **video_features}
    
    # 정렬된 키 순서로 배열 생성 (일관성 유지)
    sorted_keys = sorted(all_features.keys())
    feature_vector = np.array([all_features[k] for k in sorted_keys], dtype=np.float32)
    
    return feature_vector


def get_feature_names() -> List[str]:
    """
    특성 이름 리스트 반환 (combine_features와 동일한 순서)
    """
    form_features = extract_form_features({})
    video_features = extract_video_features({})
    all_features = {**form_features, **video_features}
    return sorted(all_features.keys())


def extract_fraud_features(video_result: Dict[str, Any]) -> np.ndarray:
    """
    영상 분석 결과에서 사기 의심 모델용 특성 추출
    
    Args:
        video_result: video_analyzer의 분석 결과
    
    Returns:
        특성 벡터 (numpy array)
    """
    features = extract_video_features(video_result)
    
    # 추가 특성: 의심 신호 관련
    events = video_result.get("events", [])
    
    # 이벤트 타입별 카운트
    collision_count = sum(1 for e in events if "collision" in e.get("type", "").lower())
    stop_count = sum(1 for e in events if "stop" in e.get("type", "").lower())
    
    features["collision_event_count"] = collision_count
    features["stop_event_count"] = stop_count
    
    # 이벤트 간격 분석 (너무 규칙적이면 의심)
    if len(events) >= 2:
        times = [e.get("t", 0) for e in events]
        intervals = np.diff(sorted(times))
        features["event_interval_std"] = float(np.std(intervals)) if len(intervals) > 0 else 0.0
    else:
        features["event_interval_std"] = 0.0
    
    sorted_keys = sorted(features.keys())
    return np.array([features[k] for k in sorted_keys], dtype=np.float32)


def get_fraud_feature_names() -> List[str]:
    """사기 의심 모델용 특성 이름 리스트"""
    sample_features = extract_video_features({})
    sample_features["collision_event_count"] = 0
    sample_features["stop_event_count"] = 0
    sample_features["event_interval_std"] = 0.0
    return sorted(sample_features.keys())


def normalize_features(features: np.ndarray, 
                       means: Optional[np.ndarray] = None, 
                       stds: Optional[np.ndarray] = None) -> np.ndarray:
    """
    특성 정규화 (z-score)
    
    Args:
        features: 원본 특성 벡터
        means: 평균값 배열 (None이면 계산)
        stds: 표준편차 배열 (None이면 계산)
    
    Returns:
        정규화된 특성 벡터
    """
    if means is None:
        means = np.mean(features, axis=0) if features.ndim > 1 else np.mean(features)
    if stds is None:
        stds = np.std(features, axis=0) if features.ndim > 1 else np.std(features)
    
    # 0으로 나누기 방지
    stds = np.where(stds == 0, 1, stds)
    
    return (features - means) / stds
