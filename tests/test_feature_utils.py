"""
특성 추출 유틸리티 테스트

feature_utils의 기능을 테스트합니다.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# 프로젝트 루트를 path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.feature_utils import (
    encode_categorical, extract_video_features, extract_form_features,
    combine_features, get_feature_names, extract_fraud_features,
    get_fraud_feature_names, normalize_features
)
from utils.constants import TIME_OF_DAY_OPTIONS, WEATHER_OPTIONS


class TestEncodeCategorical:
    """범주형 인코딩 테스트"""
    
    def test_encode_categorical_basic(self):
        """기본 원-핫 인코딩 테스트"""
        options = ["A", "B", "C"]
        
        result = encode_categorical("B", options)
        
        assert result == [0, 1, 0]
    
    def test_encode_categorical_first(self):
        """첫 번째 옵션 인코딩"""
        options = ["A", "B", "C"]
        
        result = encode_categorical("A", options)
        
        assert result == [1, 0, 0]
    
    def test_encode_categorical_last(self):
        """마지막 옵션 인코딩"""
        options = ["A", "B", "C"]
        
        result = encode_categorical("C", options)
        
        assert result == [0, 0, 1]
    
    def test_encode_categorical_unknown(self):
        """알 수 없는 값 인코딩 (모두 0)"""
        options = ["A", "B", "C"]
        
        result = encode_categorical("D", options)
        
        assert result == [0, 0, 0]
    
    def test_encode_categorical_length(self):
        """인코딩 결과 길이"""
        options = ["1", "2", "3", "4", "5"]
        
        result = encode_categorical("3", options)
        
        assert len(result) == len(options)


class TestExtractVideoFeatures:
    """영상 특성 추출 테스트"""
    
    def test_extract_video_features_basic(self):
        """기본 영상 특성 추출"""
        video_result = {
            "duration_sec": 30.0,
            "diff_series": [1.0, 2.0, 3.0, 4.0, 5.0],
            "events": [
                {"t": 10.0, "type": "collision_candidate", "score": 0.8},
                {"t": 20.0, "type": "sudden_stop", "score": 0.6}
            ]
        }
        
        features = extract_video_features(video_result)
        
        assert features["duration_sec"] == 30.0
        assert features["num_events"] == 2
        assert features["peak_max"] == 0.8
        assert features["peak_mean"] == 0.7
    
    def test_extract_video_features_empty_events(self):
        """이벤트 없는 영상"""
        video_result = {
            "duration_sec": 30.0,
            "diff_series": [1.0, 1.0, 1.0],
            "events": []
        }
        
        features = extract_video_features(video_result)
        
        assert features["num_events"] == 0
        assert features["peak_max"] == 0.0
        assert features["num_peaks"] == 0
    
    def test_extract_video_features_empty_result(self):
        """빈 결과 처리"""
        features = extract_video_features({})
        
        assert features["duration_sec"] == 0
        assert features["diff_mean"] == 0.0
    
    def test_extract_video_features_diff_series(self):
        """diff_series 통계 계산"""
        video_result = {
            "diff_series": [10.0, 20.0, 30.0, 40.0, 50.0],
            "events": []
        }
        
        features = extract_video_features(video_result)
        
        assert features["diff_mean"] == 30.0
        assert features["diff_max"] == 50.0
    
    def test_extract_video_features_shock_index(self):
        """shock_index 계산"""
        video_result = {
            "diff_series": [10.0, 10.0, 10.0],  # mean = 10
            "events": [{"t": 1.0, "type": "test", "score": 0.5}]
        }
        
        features = extract_video_features(video_result)
        
        # shock_index = peak_max / diff_mean = 0.5 / 10 = 0.05
        assert features["shock_index"] == pytest.approx(0.05, rel=0.1)
    
    def test_extract_video_features_event_density(self):
        """event_density 계산"""
        video_result = {
            "duration_sec": 10.0,
            "diff_series": [1.0],
            "events": [
                {"t": 1.0, "score": 0.5},
                {"t": 5.0, "score": 0.5}
            ]
        }
        
        features = extract_video_features(video_result)
        
        # density = 2 events / 10 sec = 0.2
        assert features["event_density"] == 0.2


class TestExtractFormFeatures:
    """폼 특성 추출 테스트"""
    
    def test_extract_form_features_basic(self):
        """기본 폼 특성 추출"""
        form_data = {
            "time_of_day": "주간",
            "weather": "맑음",
            "intersection": "교차로 아님",
            "road_type": "일반도로",
            "collision_type": "추돌(후방 충돌)",
            "speed_range": "중속(40~60km/h)",
            "lane_change": "차선 변경 없음"
        }
        
        features = extract_form_features(form_data)
        
        # 결과가 딕셔너리인지 확인
        assert isinstance(features, dict)
        
        # 특성이 생성되었는지 확인
        assert len(features) > 0
    
    def test_extract_form_features_time_encoding(self):
        """시간대 인코딩 확인"""
        form_data = {"time_of_day": "주간"}
        
        features = extract_form_features(form_data)
        
        # time_0 (주간)이 1이어야 함
        assert features["time_0"] == 1
        assert features["time_1"] == 0  # 야간
    
    def test_extract_form_features_weather_encoding(self):
        """날씨 인코딩 확인"""
        form_data = {"weather": "비"}
        
        features = extract_form_features(form_data)
        
        # 비는 인덱스 2
        assert features["weather_2"] == 1
        assert features["weather_0"] == 0  # 맑음
    
    def test_extract_form_features_empty_input(self):
        """빈 입력 처리"""
        features = extract_form_features({})
        
        # 기본값으로 처리되어야 함
        assert isinstance(features, dict)
        assert len(features) > 0


class TestCombineFeatures:
    """특성 결합 테스트"""
    
    def test_combine_features_returns_array(self):
        """결합된 특성이 numpy 배열인지 확인"""
        form_data = {"time_of_day": "주간", "weather": "맑음"}
        video_result = {
            "duration_sec": 30.0,
            "diff_series": [1.0, 2.0],
            "events": []
        }
        
        features = combine_features(form_data, video_result)
        
        assert isinstance(features, np.ndarray)
    
    def test_combine_features_consistent_length(self):
        """특성 벡터 길이 일관성"""
        form_data1 = {"time_of_day": "주간"}
        form_data2 = {"time_of_day": "야간", "weather": "비"}
        video_result = {"events": []}
        
        features1 = combine_features(form_data1, video_result)
        features2 = combine_features(form_data2, video_result)
        
        # 동일한 길이여야 함
        assert len(features1) == len(features2)
    
    def test_combine_features_matches_names(self):
        """특성 이름과 벡터 길이 일치"""
        form_data = {}
        video_result = {"events": []}
        
        features = combine_features(form_data, video_result)
        names = get_feature_names()
        
        assert len(features) == len(names)


class TestFraudFeatures:
    """사기 의심 특성 추출 테스트"""
    
    def test_extract_fraud_features_basic(self):
        """기본 사기 특성 추출"""
        video_result = {
            "duration_sec": 30.0,
            "diff_series": [1.0, 2.0, 3.0],
            "events": [
                {"t": 10.0, "type": "collision_candidate", "score": 0.8},
                {"t": 20.0, "type": "sudden_stop", "score": 0.6}
            ]
        }
        
        features = extract_fraud_features(video_result)
        
        assert isinstance(features, np.ndarray)
    
    def test_fraud_features_collision_count(self):
        """충돌 이벤트 카운트"""
        video_result = {
            "events": [
                {"t": 5.0, "type": "collision_candidate", "score": 0.8},
                {"t": 10.0, "type": "collision_candidate", "score": 0.7},
                {"t": 15.0, "type": "sudden_stop", "score": 0.6}
            ]
        }
        
        features = extract_fraud_features(video_result)
        names = get_fraud_feature_names()
        
        # collision_event_count 인덱스 찾기
        if "collision_event_count" in names:
            idx = names.index("collision_event_count")
            assert features[idx] == 2  # 2개의 collision 이벤트
    
    def test_fraud_features_names_length(self):
        """특성 이름과 벡터 길이 일치"""
        video_result = {"events": []}
        
        features = extract_fraud_features(video_result)
        names = get_fraud_feature_names()
        
        assert len(features) == len(names)


class TestNormalizeFeatures:
    """특성 정규화 테스트"""
    
    def test_normalize_features_1d(self):
        """1차원 배열 정규화"""
        features = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        
        normalized = normalize_features(features)
        
        # 평균이 약 0이어야 함
        assert np.abs(np.mean(normalized)) < 0.01
    
    def test_normalize_features_2d(self):
        """2차원 배열 정규화"""
        features = np.array([
            [10.0, 100.0],
            [20.0, 200.0],
            [30.0, 300.0]
        ])
        
        normalized = normalize_features(features)
        
        # 각 열의 평균이 약 0이어야 함
        assert np.allclose(np.mean(normalized, axis=0), [0, 0], atol=0.01)
    
    def test_normalize_features_with_provided_stats(self):
        """제공된 통계값으로 정규화"""
        features = np.array([10.0, 20.0, 30.0])
        means = np.array([20.0])
        stds = np.array([10.0])
        
        normalized = normalize_features(features, means, stds)
        
        expected = np.array([-1.0, 0.0, 1.0])
        assert np.allclose(normalized, expected)
    
    def test_normalize_features_zero_std_handling(self):
        """표준편차가 0인 경우 처리"""
        features = np.array([5.0, 5.0, 5.0])  # 모두 동일
        
        # 에러 없이 실행되어야 함
        normalized = normalize_features(features)
        
        assert not np.any(np.isnan(normalized))
        assert not np.any(np.isinf(normalized))


class TestFeatureConsistency:
    """특성 일관성 테스트"""
    
    def test_feature_names_sorted(self):
        """특성 이름이 정렬되어 있는지 확인"""
        names = get_feature_names()
        
        assert names == sorted(names)
    
    def test_fraud_feature_names_sorted(self):
        """사기 특성 이름이 정렬되어 있는지 확인"""
        names = get_fraud_feature_names()
        
        assert names == sorted(names)
    
    def test_feature_values_are_numeric(self):
        """모든 특성 값이 숫자인지 확인"""
        form_data = {
            "time_of_day": "주간",
            "weather": "맑음"
        }
        video_result = {
            "events": [{"t": 1.0, "type": "test", "score": 0.5}]
        }
        
        features = combine_features(form_data, video_result)
        
        # 모든 값이 float32로 변환 가능해야 함
        assert features.dtype == np.float32


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
