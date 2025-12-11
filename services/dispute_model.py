"""
분쟁 위험도 예측 모델 모듈

RandomForest를 사용하여 분쟁 위험도(낮/중/높)를 예측합니다.
학습 데이터가 없는 경우 synthetic 데이터로 학습합니다.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import joblib
import logging

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils.constants import (
    RANDOM_STATE, N_ESTIMATORS, SYNTHETIC_DATA_SIZE,
    DISPUTE_MODEL_PATH, RISK_LEVELS
)
from utils.io_utils import get_project_root, get_data_dir, get_models_dir
from utils.feature_utils import combine_features, get_feature_names

logger = logging.getLogger(__name__)


class DisputeRiskModel:
    """
    분쟁 위험도 예측 모델
    
    - 분쟁 위험도: 낮음(0) / 중간(1) / 높음(2)
    - 확률 + 불확실성 제공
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
        model_path = get_project_root() / DISPUTE_MODEL_PATH
        scaler_path = model_path.with_suffix('.scaler.joblib')
        
        if model_path.exists() and scaler_path.exists():
            try:
                self.model = joblib.load(model_path)
                self.scaler = joblib.load(scaler_path)
                logger.info("분쟁 위험도 모델 로드 완료")
                return True
            except Exception as e:
                logger.warning(f"모델 로드 실패: {e}")
        
        # 학습 데이터 확인
        training_data_path = get_data_dir() / "training_dispute.csv"
        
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
        
        # 특성과 레이블 분리
        if 'label' not in df.columns:
            raise ValueError("학습 데이터에 'label' 컬럼이 필요합니다")
        
        X = df.drop(columns=['label']).values
        y = df['label'].values
        
        self._train(X, y)
    
    def _train_synthetic(self) -> None:
        """Synthetic 데이터로 학습 (데모용)"""
        logger.info("Synthetic 데이터로 모델 학습 (데모용)")
        
        n_samples = SYNTHETIC_DATA_SIZE
        n_features = len(get_feature_names())
        
        # 특성 생성 (랜덤)
        np.random.seed(RANDOM_STATE)
        X = np.random.randn(n_samples, n_features)
        
        # 레이블 생성 (특정 특성 조합에 따라)
        # 가정: 높은 shock_index, 많은 이벤트 → 높은 분쟁 위험
        # 이것은 데모용 규칙입니다
        scores = X[:, 0] * 0.3 + X[:, 1] * 0.2 + np.random.randn(n_samples) * 0.5
        
        y = np.zeros(n_samples, dtype=int)
        y[scores > 0.5] = 1  # medium
        y[scores > 1.0] = 2  # high
        
        self._train(X, y)
    
    def _train(self, X: np.ndarray, y: np.ndarray) -> None:
        """모델 학습"""
        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        # 스케일링
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 모델 학습
        self.model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
            max_depth=10,
            min_samples_split=5,
            class_weight='balanced'
        )
        self.model.fit(X_train_scaled, y_train)
        
        # 정확도 로그
        train_acc = self.model.score(X_train_scaled, y_train)
        test_acc = self.model.score(X_test_scaled, y_test)
        logger.info(f"분쟁 모델 학습 완료 - Train: {train_acc:.3f}, Test: {test_acc:.3f}")
        
        self.feature_names = get_feature_names()
    
    def _save_model(self) -> None:
        """모델 저장"""
        models_dir = get_models_dir()
        model_path = models_dir / "dispute_rf.joblib"
        scaler_path = models_dir / "dispute_rf.scaler.joblib"
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"분쟁 모델 저장 완료: {model_path}")
    
    def predict(self, form_data: Dict[str, Any], 
                video_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        분쟁 위험도 예측
        
        Args:
            form_data: 폼 입력 데이터
            video_result: 영상 분석 결과
        
        Returns:
            {
                "risk_level": "low" | "medium" | "high",
                "risk_label": "낮음" | "중간" | "높음",
                "probability": float,
                "uncertainty": float,
                "probabilities": [low, medium, high],
                "is_demo": bool,
                "message": str
            }
        """
        if self.model is None:
            self.load_or_train()
        
        # 특성 추출
        features = combine_features(form_data, video_result)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # 예측
        pred_class = self.model.predict(features_scaled)[0]
        pred_proba = self.model.predict_proba(features_scaled)[0]
        
        risk_level = self.LABELS[pred_class]
        risk_info = RISK_LEVELS[risk_level]
        
        # 불확실성 계산 (확률 분포의 엔트로피 기반)
        uncertainty = self._calculate_uncertainty(pred_proba)
        
        result = {
            "risk_level": risk_level,
            "risk_label": risk_info["label"],
            "emoji": risk_info["emoji"],
            "probability": float(pred_proba[pred_class]),
            "uncertainty": uncertainty,
            "probabilities": {
                "low": float(pred_proba[0]),
                "medium": float(pred_proba[1]),
                "high": float(pred_proba[2])
            },
            "is_demo": self.is_demo_model,
            "message": self._generate_message(risk_level, pred_proba[pred_class], uncertainty)
        }
        
        return result
    
    def _calculate_uncertainty(self, proba: np.ndarray) -> float:
        """불확실성 계산 (0~1, 높을수록 불확실)"""
        # 엔트로피 기반 불확실성
        epsilon = 1e-10
        entropy = -np.sum(proba * np.log(proba + epsilon))
        max_entropy = np.log(len(proba))  # 균등분포일 때 최대
        
        uncertainty = entropy / max_entropy
        return round(uncertainty, 3)
    
    def _generate_message(self, level: str, prob: float, uncertainty: float) -> str:
        """결과 메시지 생성"""
        level_label = RISK_LEVELS[level]["label"]
        prob_pct = prob * 100
        unc_pct = uncertainty * 100
        
        msg = f"분쟁 위험도는 **{level_label}**으로 추정됩니다 (확률 {prob_pct:.0f}%, 불확실성 ±{unc_pct:.0f}%)."
        
        if self.is_demo_model:
            msg += "\n\n⚠️ *데모용 모델로 분석되었습니다. 실제 활용 시 충분한 학습 데이터가 필요합니다.*"
        
        if uncertainty > 0.5:
            msg += "\n\n📌 불확실성이 높습니다. 추가 정보 확인을 권장합니다."
        
        return msg


# 싱글톤 인스턴스
_dispute_model: Optional[DisputeRiskModel] = None


def get_dispute_model() -> DisputeRiskModel:
    """분쟁 위험도 모델 인스턴스 반환"""
    global _dispute_model
    if _dispute_model is None:
        _dispute_model = DisputeRiskModel()
        _dispute_model.load_or_train()
    return _dispute_model


def predict_dispute_risk(form_data: Dict[str, Any], 
                         video_result: Dict[str, Any]) -> Dict[str, Any]:
    """분쟁 위험도 예측 편의 함수"""
    model = get_dispute_model()
    return model.predict(form_data, video_result)
