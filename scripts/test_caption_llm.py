import os
import sys
import cv2
import yaml

# Add project root to path
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from vision_language.captioner_llava_ollama import OllamaLlavaCaptioner
from vision_language.llm_reasoner import understand_video


def main():

    with open("config/system_config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cap = cv2.VideoCapture(cfg["video"]["input_path"])
    frames = []

    for i in range(5):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append((i * 0.5, frame))

    cap.release()

    captioner = OllamaLlavaCaptioner()
    clip_caption = captioner.caption(frames)

    print("\n=== CAPTION OUTPUT ===")
    print(clip_caption.caption)

    dummy_motion = {
        "predicted_action": "walking",
        "confidence": 0.8
    }

    result = understand_video(
        clip_caption,
        dummy_motion,
        allowed_actions=[
            "jumping", "landing", "walking",
            "arm_gesture", "idle", "dynamic_movement"
        ],
        llm_cfg=cfg["llm"]
    )

    print("\n=== LLM OUTPUT ===")
    print("Action:", result.action)
    print("Confidence:", result.confidence)
    print("Summary:", result.summary)
    print("Key Events:", result.key_events)


if __name__ == "__main__":
    main()
