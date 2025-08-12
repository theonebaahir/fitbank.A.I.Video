from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
import uvicorn
import tempfile
import os
from datetime import datetime, timezone

USE_MEDIAPIPE = False
try:
    import cv2
    import mediapipe as mp
    USE_MEDIAPIPE = True
    mp_pose = mp.solutions.pose
except Exception as e:
    print("Mediapipe not installed, using fallback.")
    import cv2

app = FastAPI()

def parse_time(ts):
    try:
        return datetime.fromisoformat(ts)
    except:
        return None

def fallback_video_check(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count, brightness_sum = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_sum += gray.mean()
    cap.release()
    if frame_count == 0:
        return 0.0, "no_frames"
    avg_brightness = (brightness_sum / frame_count) / 255.0
    score = max(0.0, min(1.0, (avg_brightness - 0.15) / 0.7))
    return score, "brightness_check"

def mediapipe_video_check(video_path):
    cap = cv2.VideoCapture(video_path)
    total_visible, frames = 0, 0
    with mp_pose.Pose(static_image_mode=False) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.pose_landmarks:
                visible = sum(1 for lm in results.pose_landmarks.landmark if lm.visibility > 0.3)
                total_visible += visible
    cap.release()
    if frames == 0:
        return 0.0, "no_frames"
    score = min(1.0, (total_visible / frames) / 33.0)
    return score, "pose_check"

@app.post("/verify_video")
async def verify_video(
    userId: str = Form(...),
    timestamp: str = Form(...),
    video: UploadFile = File(...)
):
    ts = parse_time(timestamp)
    timestamp_ok = bool(ts)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(await video.read())
    tmp.close()

    if USE_MEDIAPIPE:
        score, reason = mediapipe_video_check(tmp.name)
    else:
        score, reason = fallback_video_check(tmp.name)

    os.unlink(tmp.name)

    verified = score >= 0.6 and timestamp_ok
    return {
        "userId": userId,
        "verified": verified,
        "score": round(score, 3),
        "reason": reason,
        "refund_amount": 100 if verified else 0,
        "donate": not verified
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
