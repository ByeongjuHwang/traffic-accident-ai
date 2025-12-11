"""
파일 I/O 유틸리티 모듈

파일 읽기/쓰기, 디렉토리 관리, 세션 관리 등의 유틸리티 함수를 제공합니다.
"""

import os
import json
import uuid
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
import shutil


def get_project_root() -> Path:
    """프로젝트 루트 디렉토리 반환"""
    return Path(__file__).parent.parent


def get_outputs_dir() -> Path:
    """출력 디렉토리 반환 (없으면 생성)"""
    outputs_dir = get_project_root() / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    return outputs_dir


def get_docs_dir() -> Path:
    """문서 디렉토리 반환"""
    return get_project_root() / "docs"


def get_models_dir() -> Path:
    """모델 디렉토리 반환 (없으면 생성)"""
    models_dir = get_project_root() / "models"
    models_dir.mkdir(exist_ok=True)
    return models_dir


def get_data_dir() -> Path:
    """데이터 디렉토리 반환 (없으면 생성)"""
    data_dir = get_project_root() / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir


def create_session_dir() -> Path:
    """새 세션 디렉토리 생성 및 반환"""
    session_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    session_dir = get_outputs_dir() / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    
    # 키프레임 저장용 하위 디렉토리
    (session_dir / "keyframes").mkdir(exist_ok=True)
    
    return session_dir


def save_uploaded_video(uploaded_file, session_dir: Path) -> Path:
    """
    업로드된 영상 파일을 세션 디렉토리에 저장
    
    Args:
        uploaded_file: Streamlit UploadedFile 객체
        session_dir: 세션 디렉토리 경로
    
    Returns:
        저장된 파일 경로
    """
    video_path = session_dir / uploaded_file.name
    with open(video_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return video_path


def save_json(data: Dict[Any, Any], file_path: Path) -> None:
    """JSON 파일 저장"""
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def load_json(file_path: Path) -> Optional[Dict[Any, Any]]:
    """JSON 파일 로드"""
    if not file_path.exists():
        return None
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_markdown_file(file_path: Path) -> Optional[str]:
    """마크다운 파일 읽기"""
    if not file_path.exists():
        return None
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def list_docs_files() -> List[Dict[str, Any]]:
    """
    docs/ 폴더의 문서 목록 반환
    
    Returns:
        문서 정보 리스트 [{"name": ..., "path": ..., "size": ..., "modified": ...}, ...]
    """
    docs_dir = get_docs_dir()
    if not docs_dir.exists():
        return []
    
    files = []
    for file_path in docs_dir.glob("*.md"):
        stat = file_path.stat()
        files.append({
            "name": file_path.name,
            "path": str(file_path),
            "size": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat()
        })
    
    return sorted(files, key=lambda x: x["name"])


def cleanup_old_sessions(max_age_hours: int = 24) -> int:
    """
    오래된 세션 디렉토리 정리
    
    Args:
        max_age_hours: 보존 기간 (시간)
    
    Returns:
        삭제된 세션 수
    """
    outputs_dir = get_outputs_dir()
    deleted_count = 0
    now = datetime.now()
    
    for session_dir in outputs_dir.iterdir():
        if not session_dir.is_dir():
            continue
        
        # 디렉토리 생성 시간 확인
        mtime = datetime.fromtimestamp(session_dir.stat().st_mtime)
        age_hours = (now - mtime).total_seconds() / 3600
        
        if age_hours > max_age_hours:
            shutil.rmtree(session_dir, ignore_errors=True)
            deleted_count += 1
    
    return deleted_count


def ensure_file_exists(file_path: Path, default_content: str = "") -> bool:
    """
    파일이 존재하는지 확인하고, 없으면 기본 내용으로 생성
    
    Args:
        file_path: 파일 경로
        default_content: 기본 내용
    
    Returns:
        파일이 새로 생성되었으면 True
    """
    if file_path.exists():
        return False
    
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(default_content)
    return True


def get_file_hash(file_path: Path) -> str:
    """파일의 MD5 해시 반환 (변경 감지용)"""
    import hashlib
    
    if not file_path.exists():
        return ""
    
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def format_file_size(size_bytes: int) -> str:
    """파일 크기를 읽기 쉬운 형식으로 변환"""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def safe_filename(filename: str) -> str:
    """안전한 파일명으로 변환 (특수문자 제거)"""
    import re
    # 허용 문자: 알파벳, 숫자, 한글, 점, 언더스코어, 하이픈
    safe = re.sub(r'[^\w가-힣.\-]', '_', filename)
    return safe
