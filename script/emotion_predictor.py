from pathlib import Path

import cv2
import numpy as np
import torch

from face_model import FaceCNN

EMOTION_LABELS = [
    "angry", "disgust", "fear", "happy",
    "sad", "surprise", "neutral"
]


class EmotionPredictor:
    def __init__(self, weight_path):
        self.weight_path = Path(weight_path)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if not self.weight_path.exists():
            raise FileNotFoundError(f"未找到模型权重：{self.weight_path}")

        self.model = FaceCNN().to(self.device)

        checkpoint = torch.load(
            self.weight_path,
            map_location=self.device,
            weights_only=True
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        self.model.load_state_dict(checkpoint)
        self.model.eval()

    def predict_batch(self, gray_faces):
        if not gray_faces:
            return []

        tensors = []

        for face in gray_faces:
            face = cv2.resize(face, (48, 48))
            face = cv2.equalizeHist(face)
            face = face.astype(np.float32) / 255.0
            tensors.append(face[None, :, :])

        batch = torch.from_numpy(np.stack(tensors)).to(self.device)

        with torch.no_grad():
            probabilities = torch.softmax(self.model(batch), dim=1)
            confidence, predicted = probabilities.max(dim=1)

        return [
            (EMOTION_LABELS[index], float(score))
            for index, score in zip(
                predicted.cpu().tolist(),
                confidence.cpu().tolist()
            )
        ]
