import threading
from pathlib import Path

import cv2
import numpy as np

from emotion_predictor import EmotionPredictor
from face_detector import FaceDetector
from emoji_manager_web import EmojiManager


EMOTION_COLORS = {
    "angry": (0, 0, 255),
    "disgust": (0, 255, 0),
    "fear": (0, 0, 0),
    "happy": (203, 192, 255),
    "neutral": (255, 255, 255),
    "sad": (255, 0, 0),
    "surprise": (0, 255, 255),
}


class CameraProcessor:
    def __init__(self, weight_path):
        self.weight_path = Path(weight_path)
        self.detector = FaceDetector()
        self.predictor = None
        self.load_error = ""
        self._lock = threading.Lock()

        project_root = Path(__file__).resolve().parent
        emoji_assets = project_root / "assets" / "emoji"
        self.emoji_manager = EmojiManager(emoji_assets)

        if self.weight_path.exists():
            try:
                self.predictor = EmotionPredictor(self.weight_path)
            except Exception as error:
                self.load_error = str(error)
        else:
            self.load_error = (
                "尚未放入 best_model_cnn.pth，"
                "当前只显示摄像头画面和人脸框。"
            )

    def clear_emojis(self):
        with self._lock:
            self.emoji_manager.clear()

    def process(self, frame):
        if frame is None:
            return {
                "frame": None,
                "emotion": None,
                "confidence": 0.0,
                "face_count": 0,
                "status": "",
            }

        frame = np.asarray(frame, dtype=np.uint8)
        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

        faces = self.detector.detect(gray)
        results = []

        if self.predictor is not None:
            gray_faces = [
                gray[y:y + h, x:x + w]
                for x, y, w, h in faces
            ]
            results = self.predictor.predict_batch(gray_faces)

        for index, (x, y, w, h) in enumerate(faces):
            if index < len(results):
                emotion, confidence = results[index]
                color = EMOTION_COLORS.get(emotion, (255, 255, 255))
                label = f"{emotion} {confidence:.2f}"
            else:
                color = (180, 180, 180)
                label = "face"

            cv2.rectangle(
                bgr_frame,
                (x, y),
                (x + w, y + h),
                color,
                2,
            )
            cv2.putText(
                bgr_frame,
                label,
                (x, max(y - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

        best_emotion = None
        best_confidence = 0.0
        if results:
            best_emotion, best_confidence = max(
                results,
                key=lambda item: item[1],
            )

        frame_height, frame_width = bgr_frame.shape[:2]

        with self._lock:
            self.emoji_manager.update_emotion(
                best_emotion,
                best_confidence,
                frame_width,
            )
            self.emoji_manager.update(frame_height)
            self.emoji_manager.draw(bgr_frame)

        return {
            "frame": cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB),
            "emotion": best_emotion,
            "confidence": best_confidence,
            "face_count": len(faces),
            "status": self.load_error,
        }