import os
import sys
import cv2
import yaml
import numpy as np
import json
from collections import Counter

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.frame_sampler import FrameSampler
from motion_gate.motion_gate import MotionGate
from temporal_sampling.window_generator import WindowGenerator
from pose.pose_extractor import PoseExtractor
from pose.pose_utils import draw_pose
from llm.refinement_reasoner import MotionRefinementLLM


def compute_window_statistics(poses):
    centers = []
    arm_motions = []
    leg_motions = []

    for pose in poses:
        xy = pose[:, :2]
        hip_center = (xy[11] + xy[12]) / 2.0
        centers.append(hip_center)
        arm_motions.append(np.linalg.norm(xy[9] - xy[10]))
        leg_motions.append(np.linalg.norm(xy[15] - xy[16]))

    centers = np.array(centers)

    horizontal_disp = float(centers[-1][0] - centers[0][0])
    vertical_disp = float(centers[-1][1] - centers[0][1])
    vertical_var = float(np.var(centers[:, 1]))
    mean_arm = float(np.mean(arm_motions))
    mean_leg = float(np.mean(leg_motions))
    velocity = float(np.mean(np.linalg.norm(np.diff(centers, axis=0), axis=1)))

    return {
        "horizontal_disp": horizontal_disp,
        "vertical_disp": vertical_disp,
        "vertical_var": vertical_var,
        "mean_arm": mean_arm,
        "mean_leg": mean_leg,
        "velocity": velocity
    }


def classify_window(stats, prev_action=None):
    h = abs(stats["horizontal_disp"])
    v = stats["vertical_disp"]
    vvar = stats["vertical_var"]
    arm = stats["mean_arm"]
    leg = stats["mean_leg"]
    vel = stats["velocity"]

    if v < -40 and vvar > 200:
        return "jumping"
    if prev_action == "jumping" and v > 20:
        return "landing"
    if h > 35 and leg > arm:
        return "walking"
    if arm > leg * 1.3 and arm > 15:
        return "arm_gesture"
    if vel < 2:
        return "idle"

    return "dynamic_movement"


def compute_motion_intensity(timeline_data):
    total = 0
    count = 0
    for entry in timeline_data:
        stats = entry["motion_stats"]
        if stats:
            total += abs(stats["horizontal_disp"]) + abs(stats["vertical_disp"]) + stats["velocity"]
            count += 1
    return total / max(count, 1)


def main():
    print("\n=== FINAL HYBRID MOTION + LLM SYSTEM ===\n")

    with open("config/system_config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    sampler = FrameSampler(
        video_path=cfg["video"]["input_path"],
        target_fps=cfg["video"]["target_fps"],
        output_dir=cfg["output"]["debug_frame_dir"],
        max_frames=None
    )

    frames = sampler.sample_and_save()
    frame_map = dict(frames)

    gate = MotionGate()
    frame_indices = []

    for idx, path in frames:
        frame = cv2.imread(path)
        if frame is None:
            continue
        gate.process_frame(frame)
        frame_indices.append(idx)

    fps = sampler.reader.fps
    window_generator = WindowGenerator(fps=fps, window_duration=1.0)
    windows = window_generator.generate_windows(frame_indices)

    extractor = PoseExtractor()
    llm = MotionRefinementLLM(model="llama3")

    window_actions = []
    timeline_data = []

    for w_idx, window in enumerate(windows):

        indices = np.linspace(0, len(window) - 1, 7).astype(int)
        selected = [window[i] for i in indices]

        poses = []

        for idx in selected:
            frame = cv2.imread(frame_map[idx])
            result = extractor.extract(frame)
            if result["has_pose"]:
                poses.append(result["keypoints"])

        if len(poses) < 3:
            action = "idle"
            stats = None
        else:
            stats = compute_window_statistics(poses)
            prev = window_actions[-1] if window_actions else None
            action = classify_window(stats, prev)

        window_actions.append(action)

        timeline_data.append({
            "window_index": w_idx,
            "predicted_action": action,
            "motion_stats": stats
        })

        print(f"Window {w_idx} classified as: {action}")

    os.makedirs("outputs", exist_ok=True)

    with open("outputs/timeline_data.json", "w") as jf:
        json.dump(timeline_data, jf, indent=2)

    print("\nSending timeline to LLM...\n")
    llm_result = llm.refine(timeline_data)

    print("=== LLM RESULT ===")
    print(json.dumps(llm_result, indent=2))

    rule_dominant = Counter(window_actions).most_common(1)[0][0]
    llm_dominant = llm_result.get("dominant_action", "UNKNOWN")

    window_agreement = sum(
        1 for w in window_actions if w == llm_dominant
    ) / len(window_actions)

    dominant_agreement = rule_dominant == llm_dominant

    motion_intensity = compute_motion_intensity(timeline_data)

    system_confidence = 0.5 * (1.0 if dominant_agreement else 0.0) + 0.5 * llm_result.get("confidence", 0.5)

    print("\n=== EVALUATION METRICS ===")
    print("Rule Dominant:", rule_dominant)
    print("LLM Dominant:", llm_dominant)
    print("Dominant Agreement:", dominant_agreement)
    print("Window Agreement Rate:", round(window_agreement, 3))
    print("Motion Intensity Score:", round(motion_intensity, 2))
    print("Final System Confidence:", round(system_confidence, 3))

    cap = cv2.VideoCapture(cfg["video"]["input_path"])
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(
        "outputs/final_output.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_video,
        (width, height)
    )

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        result = extractor.extract(frame)
        if result["has_pose"]:
            frame = draw_pose(frame, result["keypoints"])

        cv2.putText(
            frame,
            llm_result.get("summary", ""),
            (30, height - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 200, 255),
            2
        )

        out.write(frame)

    cap.release()
    out.release()

    print("\nFinal video saved to outputs/final_output.mp4")
    print("\nSYSTEM COMPLETE.\n")


if __name__ == "__main__":
    main()
