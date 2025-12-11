"""
사기 의심 지표 예측 모델 모듈

RandomForest를 사용하여 Fraud Risk Indicator를 예측합니다.
⚠️ 모든 결과는 참고용이며, 절대 "사기 확정" 표현을 사용하지 않습니다.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
import joblib
import logging

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils.constants import (
    RANDOM_STATE, N_ESTIMATORS, SYNTHETIC_DATA_SIZE,
    FRAUD_MODEL_PATH, RISK_LEVELS
)
from utils.io_utils import get_project_root, get_data_dir, get_models_dir
from utils.feature_utils import extract_fraud_features, get_fraud_feature_names

logger = logging.getLogger(__name__)


class FraudRiskModel:
    """
    보험 사기 의심 지표 모델
    
    ⚠️ 중요: 이 모델의 결과는 "의심 신호"이며, 절대 "사기 확정"이 아닙니다.
    
    - Fraud Risk: 낮음(0) / 중간(1) / 높음(2)
    - 확률 + 불확실성 + 추가 확인 포인트 제공
    """
    
    LABELS = ["low", "medium", "high"]
    
    def __init__(self):
        self.model: Optional[RandomForestClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.is_demo_model = False
        self.feature_names: List[str] = []
    
    def load_or_train(self) -> bool:
        """
        모델 로드 또는 학습
        
        Returns:
            True: 기존 모델 로드, False: 새로 학습
        """
        model_path = get_project_root() / FRAUD_MODEL_PATH
        scaler_path = model_path.with_suffix('.scaler.joblib')
        
        if model_path.exists() and scaler_path.exists():
            try:
                self.model = joblib.load(model_path)
                self.scaler = joblib.load(scaler_path)
                logger.info("사기 의심 모델 로드 완료")
                return True
            except Exception as e:
                logger.warning(f"모델 로드 실패: {e}")
        
        # 학습 데이터 확인
        training_data_path = get_data_dir() / "training_fraud.csv"
        
        if training_data_path.exists():
            self._train_from_csv(training_data_path)
            self.is_demo_model = False
        else:
            self._train_synthetic()
            self.is_demo_model = True
        
        # 모델 저장
        self._save_model()
        return False
    
    def _train_from_csv(self, csv_path: Path) -> None:
        """CSV 데이터로 학습"""
        logger.info(f"학습 데이터 로드: {csv_path}")
        df = pd.read_csv(csv_path)
        
        if 'label' not in df.columns:
            raise ValueError("학습 데이터에 'label' 컬럼이 필요합니다")
        
        X = df.drop(columns=['label']).values
        y = df['label'].values
        
        self._train(X, y)
    
    def _train_synthetic(self) -> None:
        """Synthetic 데이터로 학습 (데모용)"""
        logger.info("Synthetic 데이터로 사기 의심 모델 학습 (데모용)")
        
        n_samples = SYNTHETIC_DATA_SIZE
        n_features = len(get_fraud_feature_names())
        
        np.random.seed(RANDOM_STATE + 1)  # 다른 시드
        X = np.random.randn(n_samples, n_features)
        
        # 데모용 레이블 생성
        # 가정: 이상한 이벤트 패턴 → 의심 신호 증가
        scores = X[:, 0] * 0.2 + X[:, 2] * 0.3 + np.random.randn(n_samples) * 0.6
        
        y = np.zeros(n_samples, dtype=int)
        y[scores > 0.7] = 1  # medium
        y[scores > 1.2] = 2  # high
        
        self._train(X, y)
    
    def _train(self, X: np.ndarray, y: np.ndarray) -> None:
        """모델 학습"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
            max_depth=8,
            min_samples_split=10,
            class_weight='balanced'
        )
        self.model.fit(X_train_scaled, y_train)
        
        train_acc = self.model.score(X_train_scaled, y_train)
        test_acc = self.model.score(X_test_scaled, y_test)
        logger.info(f"사기 의심 모델 학습 완료 - Train: {train_acc:.3f}, Test: {test_acc:.3f}")
        
        self.feature_names = get_fraud_feature_names()
    
    def _save_model(self) -> None:
        """모델 저장"""
        models_dir = get_models_dir()
        model_path = models_dir / "fraud_rf.joblib"
        scaler_path = models_dir / "fraud_rf.scaler.joblib"
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"사기 의심 모델 저장 완료: {model_path}")
    
    def predict(self, video_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        사기 의심 지표 예측
        
        Args:
            video_result: 영상 분석 결과
        
        Returns:
            {
                "risk_level": "low" | "medium" | "high",
                "risk_label": "낮음" | "중간" | "높음",
                "probability": float,
                "uncertainty": float,
                "probabilities": {...},
                "check_points": List[str],
                "is_demo": bool,
                "message": str
            }
        """
        if self.model is None:
            self.load_or_train()
        
        features = extract_fraud_features(video_result)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        pred_class = self.model.predict(features_scaled)[0]
        pred_proba = self.model.predict_proba(features_scaled)[0]
        
        risk_level = self.LABELS[pred_class]
        risk_info = RISK_LEVELS[risk_level]
        
        uncertainty = self._calculate_uncertainty(pred_proba)
        check_points = self._get_check_points(risk_level, video_result)
        
        result = {
            "risk_level": risk_level,
            "risk_label": risk_info["label"],
            "emoji": risk_info["emoji"],
            "probability": float(pred_proba[pred_class]),
            "uncertainty": uncertainty,
            "probabilities": {
                "low": float(pred_proba[0]),
                "medium": float(pred_proba[1]) if len(pred_proba) > 1 else 0,
                "high": float(pred_proba[2]) if len(pred_proba) > 2 else 0
            },
            "check_points": check_points,
            "is_demo": self.is_demo_model,
            "message": self._generate_message(risk_level, pred_proba[pred_class], uncertainty)
        }
        
        return result
    
    def _calculate_uncertainty(self, proba: np.ndarray) -> float:
        """불확실성 계산"""
        epsilon = 1e-10
        entropy = -np.sum(proba * np.log(proba + epsilon))
        max_entropy = np.log(len(proba))
        
        return round(entropy / max_entropy, 3) if max_entropy > 0 else 0.5
    
    def _get_check_points(self, risk_level: str, 
                          video_result: Dict[str, Any]) -> List[str]:
        """추가 확인 포인트 생성"""
        points = []
        
        # 기본 확인 사항
        points.append("사고 정황과 피해 규모의 일관성 확인 필요")
        points.append("목격자 진술 또는 추가 영상 자료 확보 권장")
        
        events = video_result.get("events", [])
        
        if len(events) == 0:
            points.append("영상에서 명확한 이벤트가 감지되지 않음 - 영상 품질 확인 필요")
        
        if risk_level in ["medium", "high"]:
            points.append("전문 조사 기관 검토 고려")
            points.append("과거 사고 이력 및 보험 청구 이력 확인 권장")
        
        return points
    
    def _generate_message(self, level: str, prob: float, uncertainty: float) -> str:
        """결과 메시지 생성 (확정 표현 금지)"""
        level_label = RISK_LEVELS[level]["label"]
        prob_pct = prob * 100
        unc_pct = uncertainty * 100
        
        # ⚠️ 절대 "사기" 확정 표현 금지
        msg = f"**의심 신호 수준: {level_label}** (참고 확률 {prob_pct:.0f}%, 불확실성 ±{unc_pct:.0f}%)"
        
        msg += "\n\n⚠️ **중요**: 이 지표는 **참고용**이며, 사기 여부를 판단하지 않습니다."
        msg += "\n추가 조사와 전문가 확인이 필요합니다."
        
        if self.is_demo_model:
            msg += "\n\n📊 *데모용 모델 결과입니다.*"
        
        return msg


# 싱글톤 인스턴스
_fraud_model: Optional[FraudRiskModel] = None


def get_fraud_model() -> FraudRiskModel:
    """사기 의심 모델 인스턴스 반환"""
    global _fraud_model
    if _fraud_model is None:
        _fraud_model = FraudRiskModel()
        _fraud_model.load_or_train()
    return _fraud_model


def predict_fraud_risk(video_result: Dict[str, Any]) -> Dict[str, Any]:
    """사기 의심 지표 예측 편의 함수"""
    model = get_fraud_model()
    return model.predict(video_result)
