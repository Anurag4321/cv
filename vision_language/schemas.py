from dataclasses import dataclass
from typing import List, Dict

@dataclass
class FrameEvidence:
    t_sec: float
    tags: List[str]
    extra: Dict[str, float]

@dataclass
class ClipCaption:
    start_sec: float
    end_sec: float
    caption: str
    evidence: List[FrameEvidence]

@dataclass
class VideoUnderstanding:
    action: str
    confidence: float
    summary: str
    key_events: List[Dict]
