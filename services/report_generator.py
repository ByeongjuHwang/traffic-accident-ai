"""
리포트 생성 서비스 모듈

분석 결과를 기반으로 PDF 리포트를 생성합니다.
"""

import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import logging
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.lib.colors import HexColor, black, gray
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, ListFlowable, ListItem
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from utils.constants import SAFETY_DISCLAIMER, RISK_LEVELS

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    PDF 리포트 생성기
    
    분석 결과를 종합하여 PDF 문서를 생성합니다.
    """
    
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._setup_styles()
    
    def _setup_styles(self) -> None:
        """커스텀 스타일 설정"""
        # 제목 스타일
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=18,
            spaceAfter=12,
            alignment=TA_CENTER
        ))
        
        # 섹션 제목
        self.styles.add(ParagraphStyle(
            name='SectionTitle',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceBefore=16,
            spaceAfter=8,
            textColor=HexColor('#2C3E50')
        ))
        
        # 본문
        self.styles.add(ParagraphStyle(
            name='CustomBody',
            parent=self.styles['Normal'],
            fontSize=10,
            leading=14,
            alignment=TA_JUSTIFY
        ))
        
        # 경고문
        self.styles.add(ParagraphStyle(
            name='Warning',
            parent=self.styles['Normal'],
            fontSize=9,
            textColor=HexColor('#E74C3C'),
            backColor=HexColor('#FDEDEC'),
            borderPadding=8
        ))
        
        # 출처
        self.styles.add(ParagraphStyle(
            name='Source',
            parent=self.styles['Normal'],
            fontSize=8,
            textColor=gray,
            leftIndent=10
        ))
    
    def generate(self, 
                 form_data: Dict[str, Any],
                 video_result: Dict[str, Any],
                 dispute_result: Dict[str, Any],
                 fraud_result: Dict[str, Any],
                 fault_result: Dict[str, Any],
                 law_candidates: List[Dict[str, Any]],
                 output_path: Path) -> Path:
        """
        PDF 리포트 생성
        
        Args:
            form_data: 폼 입력 데이터
            video_result: 영상 분석 결과
            dispute_result: 분쟁 위험도 결과
            fraud_result: 사기 의심 결과
            fault_result: 과실 비율 결과
            law_candidates: 관련 법규 후보
            output_path: 출력 파일 경로
        
        Returns:
            생성된 PDF 파일 경로
        """
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )
        
        elements = []
        
        # 1. 표지 / 제목
        elements.extend(self._build_header())
        
        # 2. 면책 조항
        elements.extend(self._build_disclaimer())
        
        # 3. 사건 개요
        elements.extend(self._build_case_overview(form_data))
        
        # 4. 영상 이벤트 요약
        elements.extend(self._build_video_summary(video_result))
        
        # 5. 타임라인 표
        elements.extend(self._build_timeline_table(video_result))
        
        # 6. 키프레임 (이미지 포함 시)
        elements.extend(self._build_keyframes(video_result))
        
        elements.append(PageBreak())
        
        # 7. 분쟁 위험도
        elements.extend(self._build_dispute_section(dispute_result))
        
        # 8. Fraud Risk Indicator
        elements.extend(self._build_fraud_section(fraud_result))
        
        # 9. 관련 법규/의무 후보
        elements.extend(self._build_law_section(law_candidates))
        
        # 10. 과실비율 예상 범위
        elements.extend(self._build_fault_section(fault_result))
        
        # 11. 푸터
        elements.extend(self._build_footer())
        
        # PDF 생성
        doc.build(elements)
        
        return output_path
    
    def _build_header(self) -> List:
        """헤더 섹션"""
        elements = []
        
        elements.append(Paragraph(
            "교통사고 영상 분석 리포트",
            self.styles['CustomTitle']
        ))
        
        elements.append(Paragraph(
            f"생성일시: {datetime.now().strftime('%Y년 %m월 %d일 %H:%M')}",
            self.styles['Normal']
        ))
        
        elements.append(Spacer(1, 12))
        
        return elements
    
    def _build_disclaimer(self) -> List:
        """면책 조항"""
        elements = []
        
        disclaimer_text = """
        <b>⚠️ 중요 안내</b><br/>
        • 본 리포트의 모든 분석 결과는 <b>참고용</b>이며, 법적 판단이나 확정적 결론이 아닙니다.<br/>
        • "위반", "사기", "확정" 등의 단정적 표현은 사용되지 않습니다.<br/>
        • 실제 사고 처리 시 반드시 전문가(보험사, 변호사, 경찰 등)와 상담하세요.
        """
        
        elements.append(Paragraph(disclaimer_text, self.styles['Warning']))
        elements.append(Spacer(1, 16))
        
        return elements
    
    def _build_case_overview(self, form_data: Dict[str, Any]) -> List:
        """사건 개요"""
        elements = []
        
        elements.append(Paragraph("1. 사건 개요", self.styles['SectionTitle']))
        
        overview_data = [
            ["항목", "내용"],
            ["시간대", form_data.get("time_of_day", "미입력")],
            ["날씨", form_data.get("weather", "미입력")],
            ["교차로 여부", form_data.get("intersection", "미입력")],
            ["도로 종류", form_data.get("road_type", "미입력")],
            ["충돌 형태", form_data.get("collision_type", "미입력")],
            ["속도대", form_data.get("speed_range", "미입력")],
            ["차선변경", form_data.get("lane_change", "미입력")],
        ]
        
        table = Table(overview_data, colWidths=[4*cm, 10*cm])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#3498DB')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, gray),
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 12))
        
        return elements
    
    def _build_video_summary(self, video_result: Dict[str, Any]) -> List:
        """영상 이벤트 요약"""
        elements = []
        
        elements.append(Paragraph("2. 영상 이벤트 요약", self.styles['SectionTitle']))
        
        duration = video_result.get("duration_sec", 0)
        events = video_result.get("events", [])
        fps = video_result.get("fps_sampled", 3)
        
        summary_text = f"""
        • 영상 길이: {duration:.1f}초<br/>
        • 분석 샘플링: {fps} FPS<br/>
        • 탐지된 이벤트 후보: {len(events)}개
        """
        
        elements.append(Paragraph(summary_text, self.styles['CustomBody']))
        elements.append(Spacer(1, 8))
        
        return elements
    
    def _build_timeline_table(self, video_result: Dict[str, Any]) -> List:
        """타임라인 표"""
        elements = []
        
        elements.append(Paragraph("3. 이벤트 타임라인", self.styles['SectionTitle']))
        
        events = video_result.get("events", [])
        
        if not events:
            elements.append(Paragraph("탐지된 이벤트가 없습니다.", self.styles['CustomBody']))
        else:
            table_data = [["시간(초)", "이벤트 타입", "점수", "메모"]]
            
            for event in events:
                table_data.append([
                    f"{event.get('t', 0):.1f}",
                    event.get("type", "unknown"),
                    f"{event.get('score', 0):.2f}",
                    event.get("note", "")[:40]
                ])
            
            table = Table(table_data, colWidths=[2.5*cm, 4*cm, 2*cm, 6*cm])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), HexColor('#2ECC71')),
                ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 0.5, gray),
            ]))
            
            elements.append(table)
        
        elements.append(Spacer(1, 12))
        
        return elements
    
    def _build_keyframes(self, video_result: Dict[str, Any]) -> List:
        """키프레임 이미지"""
        elements = []
        
        keyframes = video_result.get("keyframes", [])
        
        if not keyframes:
            return elements
        
        elements.append(Paragraph("4. 키프레임 캡처", self.styles['SectionTitle']))
        
        for kf in keyframes[:3]:  # 최대 3개 이벤트
            t = kf.get("t", 0)
            paths = kf.get("paths", [])
            
            elements.append(Paragraph(f"시간: {t:.1f}초", self.styles['CustomBody']))
            
            # 이미지 추가 (존재하는 경우)
            images_row = []
            for path in paths[:3]:
                if Path(path).exists():
                    try:
                        img = Image(path, width=4*cm, height=3*cm)
                        images_row.append(img)
                    except:
                        pass
            
            if images_row:
                img_table = Table([images_row], colWidths=[4.5*cm] * len(images_row))
                elements.append(img_table)
            
            elements.append(Spacer(1, 8))
        
        return elements
    
    def _build_dispute_section(self, dispute_result: Dict[str, Any]) -> List:
        """분쟁 위험도 섹션"""
        elements = []
        
        elements.append(Paragraph("5. 분쟁 위험도 (참고)", self.styles['SectionTitle']))
        
        level = dispute_result.get("risk_label", "알 수 없음")
        prob = dispute_result.get("probability", 0) * 100
        uncertainty = dispute_result.get("uncertainty", 0) * 100
        
        content = f"""
        <b>위험도 수준:</b> {level}<br/>
        <b>확률:</b> {prob:.0f}%<br/>
        <b>불확실성:</b> ±{uncertainty:.0f}%<br/><br/>
        {dispute_result.get("message", "")}
        """
        
        elements.append(Paragraph(content, self.styles['CustomBody']))
        elements.append(Spacer(1, 12))
        
        return elements
    
    def _build_fraud_section(self, fraud_result: Dict[str, Any]) -> List:
        """사기 의심 지표 섹션"""
        elements = []
        
        elements.append(Paragraph("6. 의심 신호 지표 (참고)", self.styles['SectionTitle']))
        
        elements.append(Paragraph(
            "<b>⚠️ 이 지표는 참고용이며, 사기 여부를 판단하지 않습니다.</b>",
            self.styles['Warning']
        ))
        
        level = fraud_result.get("risk_label", "알 수 없음")
        prob = fraud_result.get("probability", 0) * 100
        
        content = f"""
        <b>의심 신호 수준:</b> {level}<br/>
        <b>참고 확률:</b> {prob:.0f}%<br/><br/>
        <b>추가 확인 포인트:</b>
        """
        
        elements.append(Paragraph(content, self.styles['CustomBody']))
        
        check_points = fraud_result.get("check_points", [])
        for point in check_points:
            elements.append(Paragraph(f"• {point}", self.styles['CustomBody']))
        
        elements.append(Spacer(1, 12))
        
        return elements
    
    def _build_law_section(self, law_candidates: List[Dict[str, Any]]) -> List:
        """관련 법규 섹션"""
        elements = []
        
        elements.append(Paragraph("7. 관련 법규/의무 후보", self.styles['SectionTitle']))
        
        if not law_candidates:
            elements.append(Paragraph(
                "관련 법규 후보를 찾을 수 없습니다.",
                self.styles['CustomBody']
            ))
        else:
            for candidate in law_candidates[:5]:
                title = candidate.get("title", "")
                content = candidate.get("content", "")
                source = candidate.get("source", "")
                
                elements.append(Paragraph(f"<b>{title}</b>", self.styles['CustomBody']))
                elements.append(Paragraph(content[:200] + "..." if len(content) > 200 else content, 
                                         self.styles['CustomBody']))
                elements.append(Paragraph(f"출처: {source}", self.styles['Source']))
                elements.append(Spacer(1, 6))
        
        elements.append(Spacer(1, 12))
        
        return elements
    
    def _build_fault_section(self, fault_result: Dict[str, Any]) -> List:
        """과실비율 섹션"""
        elements = []
        
        elements.append(Paragraph("8. 과실비율 예상 범위", self.styles['SectionTitle']))
        
        elements.append(Paragraph(
            "<b>⚠️ 아래 비율은 일반적인 범위이며, 확정된 비율이 아닙니다.</b>",
            self.styles['Warning']
        ))
        
        scenario = fault_result.get("scenario_name", "")
        ratio_range = fault_result.get("ratio_range", {})
        
        content = f"""
        <b>추정 시나리오:</b> {scenario}<br/>
        <b>설명:</b> {fault_result.get("description", "")}<br/><br/>
        <b>예상 비율 범위:</b><br/>
        • {ratio_range.get("party_a", "확인 필요")}<br/>
        • {ratio_range.get("party_b", "확인 필요")}<br/>
        """
        
        elements.append(Paragraph(content, self.styles['CustomBody']))
        
        # 확인 요소
        elements.append(Paragraph("<b>적용 전 확인 요소:</b>", self.styles['CustomBody']))
        
        check_points = fault_result.get("check_points", [])
        for point in check_points:
            elements.append(Paragraph(f"• {point}", self.styles['CustomBody']))
        
        # 출처
        elements.append(Spacer(1, 6))
        elements.append(Paragraph("<b>출처:</b>", self.styles['CustomBody']))
        
        sources = fault_result.get("sources", [])
        for source in sources:
            elements.append(Paragraph(f"• {source}", self.styles['Source']))
        
        elements.append(Spacer(1, 12))
        
        return elements
    
    def _build_footer(self) -> List:
        """푸터"""
        elements = []
        
        elements.append(Spacer(1, 24))
        
        footer_text = """
        <b>본 리포트는 참고 목적으로만 사용되어야 합니다.</b><br/>
        실제 법적 판단이나 보험 처리는 반드시 전문가와 상담하세요.<br/><br/>
        생성 도구: 교통사고 영상 분석 도구 (MVP)
        """
        
        elements.append(Paragraph(footer_text, ParagraphStyle(
            name='Footer',
            parent=self.styles['Normal'],
            fontSize=8,
            textColor=gray,
            alignment=TA_CENTER
        )))
        
        return elements
    
    def generate_to_bytes(self, 
                          form_data: Dict[str, Any],
                          video_result: Dict[str, Any],
                          dispute_result: Dict[str, Any],
                          fraud_result: Dict[str, Any],
                          fault_result: Dict[str, Any],
                          law_candidates: List[Dict[str, Any]]) -> bytes:
        """
        PDF를 바이트로 생성 (다운로드용)
        """
        buffer = BytesIO()
        
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )
        
        elements = []
        
        elements.extend(self._build_header())
        elements.extend(self._build_disclaimer())
        elements.extend(self._build_case_overview(form_data))
        elements.extend(self._build_video_summary(video_result))
        elements.extend(self._build_timeline_table(video_result))
        elements.append(PageBreak())
        elements.extend(self._build_dispute_section(dispute_result))
        elements.extend(self._build_fraud_section(fraud_result))
        elements.extend(self._build_law_section(law_candidates))
        elements.extend(self._build_fault_section(fault_result))
        elements.extend(self._build_footer())
        
        doc.build(elements)
        
        return buffer.getvalue()


# 싱글톤 인스턴스
_report_generator: Optional[ReportGenerator] = None


def get_report_generator() -> ReportGenerator:
    """리포트 생성기 인스턴스 반환"""
    global _report_generator
    if _report_generator is None:
        _report_generator = ReportGenerator()
    return _report_generator


def generate_pdf_report(form_data: Dict[str, Any],
                        video_result: Dict[str, Any],
                        dispute_result: Dict[str, Any],
                        fraud_result: Dict[str, Any],
                        fault_result: Dict[str, Any],
                        law_candidates: List[Dict[str, Any]]) -> bytes:
    """PDF 리포트 생성 편의 함수"""
    generator = get_report_generator()
    return generator.generate_to_bytes(
        form_data, video_result, dispute_result, 
        fraud_result, fault_result, law_candidates
    )
