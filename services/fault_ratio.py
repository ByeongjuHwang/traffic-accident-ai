"""
과실 비율 추정 서비스 모듈

⚠️ 중요: 과실 비율을 "직접 예측"하지 않습니다.
시나리오 기반으로 "예상 범위 + 확인 요소 + 출처"만 제공합니다.
"""

import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import logging

from utils.constants import FAULT_SCENARIOS, COLLISION_TYPE_OPTIONS
from utils.io_utils import get_docs_dir, read_markdown_file

logger = logging.getLogger(__name__)


class FaultRatioEstimator:
    """
    과실 비율 추정 서비스
    
    ⚠️ 이 서비스는 과실 비율을 확정하지 않습니다.
    시나리오 기반으로 예상 범위와 확인 요소를 제공합니다.
    """
    
    def __init__(self):
        self.docs_dir = get_docs_dir()
        self.scenario_doc_path = self.docs_dir / "과실비율_시나리오_요약.md"
        self.scenario_content: Optional[str] = None
        self._load_scenario_doc()
    
    def _load_scenario_doc(self) -> None:
        """시나리오 문서 로드"""
        if self.scenario_doc_path.exists():
            self.scenario_content = read_markdown_file(self.scenario_doc_path)
        else:
            logger.warning(f"과실비율 시나리오 문서를 찾을 수 없습니다: {self.scenario_doc_path}")
            self.scenario_content = None
    
    def estimate(self, form_data: Dict[str, Any], 
                 video_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        과실 비율 예상 범위 추정
        
        Args:
            form_data: 폼 입력 데이터
            video_result: 영상 분석 결과
        
        Returns:
            {
                "scenario": str,
                "scenario_name": str,
                "ratio_range": {"party_a": str, "party_b": str},
                "check_points": List[str],
                "sources": List[str],
                "confidence": str,
                "message": str
            }
        """
        # 1. 시나리오 추정
        scenario_key = self._infer_scenario(form_data)
        scenario_info = FAULT_SCENARIOS.get(scenario_key, FAULT_SCENARIOS["rear_end"])
        
        # 2. 문서에서 상세 정보 검색
        doc_info = self._search_scenario_doc(scenario_key, scenario_info["name"])
        
        # 3. 결과 구성
        result = {
            "scenario": scenario_key,
            "scenario_name": scenario_info["name"],
            "description": scenario_info["description"],
            "ratio_range": self._format_ratio_range(scenario_info, doc_info),
            "check_points": self._get_check_points(scenario_info, form_data),
            "sources": self._get_sources(scenario_key, doc_info),
            "confidence": "중간" if self.scenario_content else "낮음",
            "message": self._generate_message(scenario_info, form_data)
        }
        
        return result
    
    def _infer_scenario(self, form_data: Dict[str, Any]) -> str:
        """폼 데이터에서 사고 시나리오 추정"""
        collision_type = form_data.get("collision_type", "")
        intersection = form_data.get("intersection", "")
        lane_change = form_data.get("lane_change", "")
        
        # 충돌 형태 기반 시나리오 매핑
        if "추돌" in collision_type or "후방" in collision_type:
            return "rear_end"
        
        if "차선" in collision_type or "끼어들기" in collision_type:
            return "lane_change"
        
        if "차선 변경" in lane_change and lane_change != "차선 변경 없음":
            return "lane_change"
        
        if "후진" in collision_type:
            return "reverse"
        
        if "회전" in collision_type or "좌회전" in collision_type or "우회전" in collision_type:
            return "turn"
        
        if "교차로" in intersection:
            if "신호" in intersection and "비신호" not in intersection:
                return "intersection_signal"
            else:
                return "intersection_no_signal"
        
        if "측면" in collision_type or "T-bone" in collision_type:
            return "intersection_no_signal"
        
        # 기본값
        return "rear_end"
    
    def _search_scenario_doc(self, scenario_key: str, 
                              scenario_name: str) -> Dict[str, Any]:
        """시나리오 문서에서 관련 정보 검색"""
        if not self.scenario_content:
            return {}
        
        info = {
            "found": False,
            "section": "",
            "ratio_detail": "",
            "additional_points": []
        }
        
        # 섹션 검색 (## 제목 찾기)
        patterns = [
            rf"##\s*{re.escape(scenario_name)}",
            rf"##\s*.*{scenario_key}.*",
            rf"##\s*.*{scenario_name.split()[0]}.*"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.scenario_content, re.IGNORECASE)
            if match:
                # 해당 섹션 추출
                start = match.start()
                next_section = re.search(r"\n##\s", self.scenario_content[start + 1:])
                end = start + next_section.start() if next_section else len(self.scenario_content)
                
                section_content = self.scenario_content[start:end]
                info["found"] = True
                info["section"] = section_content
                
                # 비율 정보 추출
                ratio_match = re.search(r"(\d+)[:\s~-]+(\d+)", section_content)
                if ratio_match:
                    info["ratio_detail"] = f"A({ratio_match.group(1)}) : B({ratio_match.group(2)})"
                
                break
        
        return info
    
    def _format_ratio_range(self, scenario_info: Dict, 
                            doc_info: Dict) -> Dict[str, Any]:
        """과실 비율 포맷팅 (특정 값으로 표시)"""
        base_ratio = scenario_info.get("base_ratio", {})
        party_labels = scenario_info.get("party_labels", {})
        
        # 기본 비율 사용 (숫자 값)
        keys = list(base_ratio.keys())
        if len(keys) >= 2:
            key_a, key_b = keys[0], keys[1]
            ratio_a = base_ratio[key_a]
            ratio_b = base_ratio[key_b]
            label_a = party_labels.get(key_a, key_a)
            label_b = party_labels.get(key_b, key_b)
            
            return {
                "party_a": f"{label_a}: {ratio_a}%",
                "party_a_value": ratio_a,
                "party_a_key": key_a,
                "party_a_label": label_a,
                "party_b": f"{label_b}: {ratio_b}%",
                "party_b_value": ratio_b,
                "party_b_key": key_b,
                "party_b_label": label_b,
                "note": "⚠️ 추정 비율이며, 실제 비율은 구체적 상황에 따라 달라질 수 있습니다"
            }
        
        return {
            "party_a": "확인 필요",
            "party_a_value": 50,
            "party_b": "확인 필요",
            "party_b_value": 50,
            "note": "추가 정보 필요"
        }
    
    def _get_check_points(self, scenario_info: Dict, 
                          form_data: Dict[str, Any]) -> List[str]:
        """확인 요소 리스트"""
        points = scenario_info.get("check_points", []).copy()
        
        # 추가 확인 사항
        if form_data.get("weather") not in ["맑음", None, ""]:
            points.append("날씨/도로 상태가 사고에 미친 영향")
        
        if form_data.get("time_of_day") == "야간":
            points.append("야간 시인성 및 조명 상태")
        
        if "고속" in form_data.get("road_type", ""):
            points.append("고속도로 규정 준수 여부")
        
        points.append("블랙박스 영상의 시야 범위 및 화질")
        
        return points
    
    def _get_sources(self, scenario_key: str, doc_info: Dict) -> List[str]:
        """출처 정보"""
        sources = []
        
        if doc_info.get("found"):
            sources.append(f"과실비율_시나리오_요약.md#{scenario_key}")
        
        # 기본 출처 추가
        sources.append("대한손해보험협회 과실비율 인정기준")
        sources.append("교통사고 과실비율 판례집")
        
        return sources[:5]  # 최대 5개
    
    def _generate_message(self, scenario_info: Dict, 
                          form_data: Dict[str, Any]) -> str:
        """결과 메시지 생성"""
        scenario_name = scenario_info["name"]
        base_ratio = scenario_info.get("base_ratio", {})
        party_labels = scenario_info.get("party_labels", {})
        
        msg = f"**추정 시나리오: {scenario_name}**\n\n"
        msg += scenario_info["description"] + "\n\n"
        
        # 과실 비율 표시
        keys = list(base_ratio.keys())
        if len(keys) >= 2:
            key_a, key_b = keys[0], keys[1]
            ratio_a = base_ratio[key_a]
            ratio_b = base_ratio[key_b]
            label_a = party_labels.get(key_a, key_a)
            label_b = party_labels.get(key_b, key_b)
            msg += f"📊 **추정 과실 비율**: {label_a} **{ratio_a}%** : {label_b} **{ratio_b}%**\n\n"
        
        msg += "⚠️ **주의사항**:\n"
        msg += "- 위 과실 비율은 **추정치**이며, 확정된 비율이 아닙니다.\n"
        msg += "- 실제 과실 비율은 구체적인 사고 정황, 증거, 과거 판례에 따라 달라집니다.\n"
        msg += "- 반드시 보험사, 변호사 등 전문가와 상담하세요.\n"
        
        return msg
    
    def get_scenario_list(self) -> List[Dict[str, str]]:
        """지원하는 시나리오 목록 반환"""
        return [
            {"key": key, "name": info["name"], "description": info["description"]}
            for key, info in FAULT_SCENARIOS.items()
        ]


# 싱글톤 인스턴스
_estimator: Optional[FaultRatioEstimator] = None


def get_fault_estimator() -> FaultRatioEstimator:
    """과실 비율 추정기 인스턴스 반환"""
    global _estimator
    if _estimator is None:
        _estimator = FaultRatioEstimator()
    return _estimator


def estimate_fault_ratio(form_data: Dict[str, Any], 
                         video_result: Dict[str, Any]) -> Dict[str, Any]:
    """과실 비율 추정 편의 함수"""
    estimator = get_fault_estimator()
    return estimator.estimate(form_data, video_result)
