class EmojiParticle:
    def __init__(self, emotion, x, y, size=48):
        self.emotion = emotion
        self.x = float(x)
        self.y = float(y)
        self.size = int(size)
        self.velocity_y = 0.0
        self.gravity = 0.8
        self.stopped = False

    def update(self, frame_height, particles):
        if self.stopped:
            return

        self.velocity_y += self.gravity
        next_y = self.y + self.velocity_y
        floor_y = frame_height - self.size

        if next_y >= floor_y:
            self.y = floor_y
            self.velocity_y = 0.0
            self.stopped = True
            return

        for other in particles:
            if other is self or not other.stopped:
                continue

            horizontal_overlap = (
                self.x < other.x + other.size
                and self.x + self.size > other.x
            )

            current_bottom = self.y + self.size
            next_bottom = next_y + self.size

            if (
                horizontal_overlap
                and current_bottom <= other.y
                and next_bottom >= other.y
            ):
                self.y = other.y - self.size
                self.velocity_y = 0.0
                self.stopped = True
                return

        self.y = next_y
