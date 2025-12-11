"""
영상 분석 서비스 모듈

OpenCV를 사용하여 블랙박스 영상을 분석하고,
충돌/급격 변화 후보 구간을 탐지합니다.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging

from utils.constants import (
    VIDEO_SAMPLE_FPS, DIFF_SMOOTHING_WINDOW, PEAK_TOP_K,
    PEAK_THRESHOLD_RATIO, KEYFRAME_OFFSET_SEC, EVENT_TYPES
)

logger = logging.getLogger(__name__)


class VideoAnalyzer:
    """
    블랙박스 영상 분석 클래스
    
    - 프레임 샘플링 및 차이 시계열 생성
    - 피크 탐지를 통한 이벤트 후보 구간 식별
    - 키프레임 추출 및 저장
    """
    
    def __init__(self, sample_fps: int = VIDEO_SAMPLE_FPS):
        """
        Args:
            sample_fps: 샘플링 FPS (기본: 3)
        """
        self.sample_fps = sample_fps
        self.smoothing_window = DIFF_SMOOTHING_WINDOW
        self.peak_top_k = PEAK_TOP_K
        self.peak_threshold_ratio = PEAK_THRESHOLD_RATIO
        self.keyframe_offset = KEYFRAME_OFFSET_SEC
    
    def analyze(self, video_path: str, output_dir: str) -> Dict[str, Any]:
        """
        영상 분석 수행
        
        Args:
            video_path: 영상 파일 경로
            output_dir: 키프레임 저장 디렉토리
        
        Returns:
            분석 결과 딕셔너리:
            {
                "duration_sec": float,
                "fps_sampled": int,
                "diff_series": List[float],
                "events": List[Dict],
                "keyframes": List[Dict]
            }
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        keyframes_dir = output_dir / "keyframes"
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        
        # 영상 열기
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"영상 파일을 열 수 없습니다: {video_path}")
        
        # 영상 정보
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / original_fps if original_fps > 0 else 0
        
        logger.info(f"영상 정보: {duration_sec:.1f}초, {original_fps:.1f}fps, {total_frames}프레임")
        
        # 샘플링 간격 계산
        frame_interval = max(1, int(original_fps / self.sample_fps))
        
        # 프레임 차이 시계열 생성
        diff_series, timestamps = self._compute_diff_series(cap, frame_interval, original_fps)
        cap.release()
        
        if len(diff_series) == 0:
            return {
                "duration_sec": duration_sec,
                "fps_sampled": self.sample_fps,
                "diff_series": [],
                "events": [],
                "keyframes": []
            }
        
        # 스무딩
        smoothed_diff = self._smooth_series(diff_series)
        
        # 피크 탐지
        peaks = self._detect_peaks(smoothed_diff, timestamps)
        
        # 이벤트 생성
        events = self._create_events(peaks, smoothed_diff, timestamps)
        
        # 키프레임 추출
        keyframes = self._extract_keyframes(
            video_path, events, keyframes_dir, original_fps
        )
        
        return {
            "duration_sec": duration_sec,
            "fps_sampled": self.sample_fps,
            "diff_series": [float(d) for d in smoothed_diff],
            "events": events,
            "keyframes": keyframes
        }
    
    def _compute_diff_series(self, cap: cv2.VideoCapture, 
                              frame_interval: int, 
                              fps: float) -> tuple:
        """프레임 간 차이 시계열 계산"""
        diff_series = []
        timestamps = []
        
        prev_gray = None
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % frame_interval == 0:
                # 그레이스케일 변환 및 리사이즈 (속도 향상)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (320, 240))
                
                if prev_gray is not None:
                    # 프레임 간 절대 차이의 평균
                    diff = cv2.absdiff(prev_gray, gray)
                    diff_mean = np.mean(diff)
                    diff_series.append(diff_mean)
                    timestamps.append(frame_idx / fps)
                
                prev_gray = gray
            
            frame_idx += 1
        
        return diff_series, timestamps
    
    def _smooth_series(self, series: List[float]) -> np.ndarray:
        """시계열 스무딩 (이동 평균)"""
        if len(series) < self.smoothing_window:
            return np.array(series)
        
        kernel = np.ones(self.smoothing_window) / self.smoothing_window
        smoothed = np.convolve(series, kernel, mode='same')
        return smoothed
    
    def _detect_peaks(self, diff_series: np.ndarray, 
                      timestamps: List[float]) -> List[Dict]:
        """피크 탐지"""
        if len(diff_series) == 0:
            return []
        
        max_diff = np.max(diff_series)
        threshold = max_diff * self.peak_threshold_ratio
        
        # 로컬 최대값 찾기
        peaks = []
        for i in range(1, len(diff_series) - 1):
            if (diff_series[i] > diff_series[i-1] and 
                diff_series[i] > diff_series[i+1] and
                diff_series[i] >= threshold):
                peaks.append({
                    "index": i,
                    "timestamp": timestamps[i] if i < len(timestamps) else 0,
                    "value": float(diff_series[i]),
                    "score": float(diff_series[i] / max_diff)
                })
        
        # 상위 K개 선택
        peaks = sorted(peaks, key=lambda x: x["value"], reverse=True)[:self.peak_top_k]
        
        # 시간순 정렬
        peaks = sorted(peaks, key=lambda x: x["timestamp"])
        
        return peaks
    
    def _create_events(self, peaks: List[Dict], 
                       diff_series: np.ndarray, 
                       timestamps: List[float]) -> List[Dict]:
        """피크에서 이벤트 생성"""
        events = []
        
        for peak in peaks:
            idx = peak["index"]
            t = peak["timestamp"]
            score = peak["score"]
            
            # 이벤트 타입 결정
            event_type = self._classify_event(idx, diff_series)
            
            event = {
                "t": round(t, 2),
                "type": event_type,
                "score": round(score, 3),
                "note": self._generate_event_note(event_type, score)
            }
            events.append(event)
        
        return events
    
    def _classify_event(self, idx: int, diff_series: np.ndarray) -> str:
        """이벤트 타입 분류"""
        window = 5
        
        # 전후 변화량 분석
        start = max(0, idx - window)
        end = min(len(diff_series), idx + window)
        
        before = diff_series[start:idx]
        after = diff_series[idx:end]
        
        # 급감속/정지 의심: 피크 후 변화량이 급격히 감소
        if len(after) > 2:
            after_trend = np.mean(after[1:]) - after[0] if len(after) > 1 else 0
            if after_trend < -np.std(diff_series) * 0.5:
                return "sudden_stop"
        
        # 기본: 충돌/급격 변화 후보
        return "collision_candidate"
    
    def _generate_event_note(self, event_type: str, score: float) -> str:
        """이벤트 설명 노트 생성"""
        event_info = EVENT_TYPES.get(event_type, {})
        label = event_info.get("label", "알 수 없는 이벤트")
        
        if score >= 0.8:
            intensity = "강한"
        elif score >= 0.5:
            intensity = "중간 수준의"
        else:
            intensity = "약한"
        
        return f"{intensity} {label} 탐지 (점수: {score:.2f})"
    
    def _extract_keyframes(self, video_path: Path, 
                           events: List[Dict],
                           output_dir: Path,
                           fps: float) -> List[Dict]:
        """이벤트 시점의 키프레임 추출"""
        keyframes = []
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return keyframes
        
        for event in events:
            t = event["t"]
            paths = []
            
            # t-2초, t, t+2초 프레임 캡처
            offsets = [-self.keyframe_offset, 0, self.keyframe_offset]
            
            for offset in offsets:
                target_time = max(0, t + offset)
                target_frame = int(target_time * fps)
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                ret, frame = cap.read()
                
                if ret:
                    filename = f"keyframe_{t:.1f}s_{offset:+.0f}s.png"
                    filepath = output_dir / filename
                    cv2.imwrite(str(filepath), frame)
                    paths.append(str(filepath))
            
            if paths:
                keyframes.append({
                    "t": t,
                    "paths": paths
                })
        
        cap.release()
        return keyframes


def analyze_video(video_path: str, output_dir: str, 
                  progress_callback: Optional[callable] = None) -> Dict[str, Any]:
    """
    영상 분석 편의 함수
    
    Args:
        video_path: 영상 파일 경로
        output_dir: 출력 디렉토리
        progress_callback: 진행률 콜백 함수 (0~100)
    
    Returns:
        분석 결과
    """
    analyzer = VideoAnalyzer()
    
    if progress_callback:
        progress_callback(10)
    
    result = analyzer.analyze(video_path, output_dir)
    
    if progress_callback:
        progress_callback(100)
    
    return result
