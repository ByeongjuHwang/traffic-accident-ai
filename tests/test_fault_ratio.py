"""
과실 비율 추정기 테스트

FaultRatioEstimator의 기능을 테스트합니다.
"""

import pytest
import sys
from pathlib import Path

# 프로젝트 루트를 path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from services.fault_ratio import FaultRatioEstimator, estimate_fault_ratio


class TestFaultRatioEstimator:
    """FaultRatioEstimator 테스트 클래스"""
    
    @pytest.fixture
    def estimator(self):
        """테스트용 Estimator 인스턴스"""
        return FaultRatioEstimator()
    
    # === 시나리오 추론 테스트 ===
    
    def test_infer_scenario_rear_end(self, estimator):
        """추돌 시나리오 추론 테스트"""
        form_data = {
            "collision_type": "추돌(후방 충돌)",
            "intersection": "교차로 아님",
            "lane_change": "차선 변경 없음"
        }
        
        scenario = estimator._infer_scenario(form_data)
        assert scenario == "rear_end"
    
    def test_infer_scenario_lane_change(self, estimator):
        """차선 변경 시나리오 추론 테스트"""
        form_data = {
            "collision_type": "차선 변경 관련",
            "intersection": "교차로 아님",
            "lane_change": "상대 차량 차선 변경 의심"
        }
        
        scenario = estimator._infer_scenario(form_data)
        assert scenario == "lane_change"
    
    def test_infer_scenario_intersection_signal(self, estimator):
        """신호 교차로 시나리오 추론 테스트"""
        form_data = {
            "collision_type": "측면 충돌(T-bone)",
            "intersection": "신호 교차로",
            "lane_change": "차선 변경 없음"
        }
        
        scenario = estimator._infer_scenario(form_data)
        assert scenario == "intersection_signal"
    
    def test_infer_scenario_intersection_no_signal(self, estimator):
        """비신호 교차로 시나리오 추론 테스트"""
        form_data = {
            "collision_type": "측면 충돌(T-bone)",
            "intersection": "비신호 교차로",
            "lane_change": "차선 변경 없음"
        }
        
        scenario = estimator._infer_scenario(form_data)
        assert scenario == "intersection_no_signal"
    
    def test_infer_scenario_reverse(self, estimator):
        """후진 시나리오 추론 테스트"""
        form_data = {
            "collision_type": "후진 충돌",
            "intersection": "교차로 아님",
            "lane_change": "차선 변경 없음"
        }
        
        scenario = estimator._infer_scenario(form_data)
        assert scenario == "reverse"
    
    def test_infer_scenario_turn(self, estimator):
        """회전 시나리오 추론 테스트"""
        form_data = {
            "collision_type": "회전(좌/우회전) 관련",
            "intersection": "신호 교차로",
            "lane_change": "차선 변경 없음"
        }
        
        scenario = estimator._infer_scenario(form_data)
        assert scenario == "turn"
    
    # === 전체 추정 테스트 ===
    
    def test_estimate_returns_required_fields(self, estimator):
        """추정 결과에 필수 필드가 포함되는지 테스트"""
        form_data = {
            "collision_type": "추돌(후방 충돌)",
            "intersection": "교차로 아님",
            "lane_change": "차선 변경 없음",
            "weather": "맑음",
            "time_of_day": "주간",
            "road_type": "일반도로"
        }
        
        video_result = {
            "duration_sec": 30.0,
            "events": [{"t": 15.0, "type": "collision_candidate", "score": 0.8}]
        }
        
        result = estimator.estimate(form_data, video_result)
        
        # 필수 필드 확인
        assert "scenario" in result
        assert "scenario_name" in result
        assert "ratio_range" in result
        assert "check_points" in result
        assert "sources" in result
        assert "message" in result
    
    def test_estimate_rear_end_ratio(self, estimator):
        """추돌 사고 과실 비율 테스트"""
        form_data = {
            "collision_type": "추돌(후방 충돌)",
            "intersection": "교차로 아님",
            "lane_change": "차선 변경 없음"
        }
        
        video_result = {"events": []}
        
        result = estimator.estimate(form_data, video_result)
        
        assert result["scenario"] == "rear_end"
        assert result["scenario_name"] == "추돌 사고"
        
        # 특정 과실 비율 값 확인
        ratio_range = result["ratio_range"]
        assert "party_a_value" in ratio_range
        assert "party_b_value" in ratio_range
        assert isinstance(ratio_range["party_a_value"], int)
        assert isinstance(ratio_range["party_b_value"], int)
        assert ratio_range["party_a_value"] + ratio_range["party_b_value"] == 100
    
    def test_estimate_includes_check_points(self, estimator):
        """확인 요소가 포함되는지 테스트"""
        form_data = {
            "collision_type": "추돌(후방 충돌)",
            "intersection": "교차로 아님",
            "lane_change": "차선 변경 없음"
        }
        
        video_result = {"events": []}
        
        result = estimator.estimate(form_data, video_result)
        
        assert len(result["check_points"]) > 0
        # 블랙박스 관련 확인 사항 포함 여부
        assert any("블랙박스" in point for point in result["check_points"])
    
    def test_estimate_includes_sources(self, estimator):
        """출처가 포함되는지 테스트"""
        form_data = {
            "collision_type": "추돌(후방 충돌)"
        }
        
        video_result = {"events": []}
        
        result = estimator.estimate(form_data, video_result)
        
        assert len(result["sources"]) >= 1
        assert len(result["sources"]) <= 5  # 최대 5개
    
    def test_estimate_weather_check_point(self, estimator):
        """악천후 시 추가 확인 요소 테스트"""
        form_data = {
            "collision_type": "추돌(후방 충돌)",
            "weather": "비"
        }
        
        video_result = {"events": []}
        
        result = estimator.estimate(form_data, video_result)
        
        # 날씨 관련 확인 사항 포함 여부
        assert any("날씨" in point or "도로" in point for point in result["check_points"])
    
    def test_estimate_night_check_point(self, estimator):
        """야간 사고 시 추가 확인 요소 테스트"""
        form_data = {
            "collision_type": "추돌(후방 충돌)",
            "time_of_day": "야간"
        }
        
        video_result = {"events": []}
        
        result = estimator.estimate(form_data, video_result)
        
        # 야간 관련 확인 사항 포함 여부
        assert any("야간" in point or "시인성" in point or "조명" in point 
                   for point in result["check_points"])
    
    # === 편의 함수 테스트 ===
    
    def test_estimate_fault_ratio_function(self):
        """estimate_fault_ratio 편의 함수 테스트"""
        form_data = {
            "collision_type": "차선 변경 관련"
        }
        
        video_result = {"events": []}
        
        result = estimate_fault_ratio(form_data, video_result)
        
        assert result is not None
        assert "scenario" in result
        assert "ratio_range" in result
    
    # === 시나리오 목록 테스트 ===
    
    def test_get_scenario_list(self, estimator):
        """지원 시나리오 목록 테스트"""
        scenarios = estimator.get_scenario_list()
        
        assert len(scenarios) > 0
        
        # 필수 시나리오 확인
        scenario_keys = [s["key"] for s in scenarios]
        assert "rear_end" in scenario_keys
        assert "lane_change" in scenario_keys
        assert "intersection_signal" in scenario_keys
    
    # === 메시지 테스트 ===
    
    def test_message_no_definitive_language(self, estimator):
        """확정 표현이 없는지 테스트"""
        form_data = {"collision_type": "추돌(후방 충돌)"}
        video_result = {"events": []}
        
        result = estimator.estimate(form_data, video_result)
        message = result["message"]
        
        # 확정 표현 금지 확인
        forbidden_words = ["확정", "위반이다", "책임이다", "사기다"]
        for word in forbidden_words:
            assert word not in message, f"금지 표현 '{word}'이 메시지에 포함됨"


class TestFaultRatioEdgeCases:
    """엣지 케이스 테스트"""
    
    def test_empty_form_data(self):
        """빈 폼 데이터 처리 테스트"""
        estimator = FaultRatioEstimator()
        
        result = estimator.estimate({}, {"events": []})
        
        # 기본 시나리오(rear_end)로 처리되어야 함
        assert result["scenario"] == "rear_end"
    
    def test_unknown_collision_type(self):
        """알 수 없는 충돌 형태 처리 테스트"""
        estimator = FaultRatioEstimator()
        
        form_data = {
            "collision_type": "알 수 없는 형태"
        }
        
        result = estimator.estimate(form_data, {"events": []})
        
        # 기본 시나리오로 처리
        assert result["scenario"] is not None
    
    def test_mixed_signals(self):
        """혼합 신호 처리 테스트"""
        estimator = FaultRatioEstimator()
        
        # 추돌과 차선변경이 동시에 언급된 경우
        form_data = {
            "collision_type": "추돌(후방 충돌)",
            "lane_change": "상대 차량 차선 변경 의심"
        }
        
        result = estimator.estimate(form_data, {"events": []})
        
        # 어떤 시나리오로든 처리되어야 함
        assert result["scenario"] in ["rear_end", "lane_change"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
