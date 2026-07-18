import time
from pathlib import Path

import cv2
import numpy as np

from emoji_particle_web import EmojiParticle


class EmojiManager:
    def __init__(self, assets_root):
        self.assets_root = Path(assets_root)
        self.images = {}
        self.particles = []

        self.pending_emotion = None
        self.last_spawned_emotion = None
        self.stable_count = 0
        self.last_spawn_time = 0.0

        # 连续识别到同一情绪 2 帧后才确认变化，避免抖动误触发。
        self.required_stable_frames = 2
        # 按你的要求：置信度必须大于 0.6。
        self.confidence_threshold = 0.60
        self.spawn_cooldown = 0.8
        self.max_particles = 40
        self.min_emoji_size = 36
        self.max_emoji_size = 110

        self.load_images()

    def load_images(self):
        emotions = [
            "angry", "disgust", "fear", "happy",
            "sad", "surprise", "neutral"
        ]

        for emotion in emotions:
            path = self.assets_root / f"{emotion}.png"
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

            if image is None:
                raise FileNotFoundError(f"未找到 emoji 素材：{path}")
            if len(image.shape) != 3 or image.shape[2] != 4:
                raise ValueError(f"emoji 必须是带透明通道的 PNG：{path}")

            self.images[emotion] = image

    def update_emotion(self, emotion, confidence, frame_width):
        if not emotion or confidence <= self.confidence_threshold:
            self.pending_emotion = None
            self.stable_count = 0
            return

        if emotion == self.pending_emotion:
            self.stable_count += 1
        else:
            self.pending_emotion = emotion
            self.stable_count = 1

        now = time.time()
        should_spawn = (
            self.stable_count >= self.required_stable_frames
            and emotion != self.last_spawned_emotion
            and now - self.last_spawn_time >= self.spawn_cooldown
        )

        if should_spawn:
            self.spawn(emotion, confidence, frame_width)
            self.last_spawned_emotion = emotion
            self.last_spawn_time = now
            self.stable_count = 0

    def confidence_to_size(self, confidence):
        confidence = float(np.clip(confidence, self.confidence_threshold, 1.0))
        normalized = (
            confidence - self.confidence_threshold
        ) / (
            1.0 - self.confidence_threshold
        )
        size = self.min_emoji_size + normalized * (
            self.max_emoji_size - self.min_emoji_size
        )
        return int(size)

    def spawn(self, emotion, confidence, frame_width):
        if len(self.particles) >= self.max_particles:
            self.particles.pop(0)

        size = self.confidence_to_size(confidence)
        max_x = max(frame_width - size, 0)
        x = int(np.random.randint(0, max_x + 1))
        y = -size

        self.particles.append(
            EmojiParticle(
                emotion=emotion,
                x=x,
                y=y,
                size=size,
            )
        )

    def update(self, frame_height):
        for particle in self.particles:
            particle.update(frame_height, self.particles)

    def draw(self, frame):
        for particle in self.particles:
            emoji = self.images[particle.emotion]
            emoji = cv2.resize(
                emoji,
                (particle.size, particle.size),
                interpolation=cv2.INTER_AREA,
            )
            self.overlay_png(
                frame,
                emoji,
                int(particle.x),
                int(particle.y),
            )

    @staticmethod
    def overlay_png(background, foreground, x, y):
        foreground_height, foreground_width = foreground.shape[:2]
        background_height, background_width = background.shape[:2]

        start_x = max(x, 0)
        start_y = max(y, 0)
        end_x = min(x + foreground_width, background_width)
        end_y = min(y + foreground_height, background_height)

        if start_x >= end_x or start_y >= end_y:
            return

        fg_start_x = start_x - x
        fg_start_y = start_y - y
        fg_end_x = fg_start_x + end_x - start_x
        fg_end_y = fg_start_y + end_y - start_y

        foreground_region = foreground[
            fg_start_y:fg_end_y,
            fg_start_x:fg_end_x,
        ]
        background_region = background[start_y:end_y, start_x:end_x]

        alpha = foreground_region[:, :, 3:4].astype(np.float32) / 255.0
        foreground_rgb = foreground_region[:, :, :3].astype(np.float32)
        background_rgb = background_region.astype(np.float32)

        result = foreground_rgb * alpha + background_rgb * (1.0 - alpha)
        background[start_y:end_y, start_x:end_x] = result.astype(np.uint8)

    def clear(self):
        self.particles.clear()
        self.pending_emotion = None
        self.last_spawned_emotion = None
        self.stable_count = 0
        self.last_spawn_time = 0.0
