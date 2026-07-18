import cv2


class FaceDetector:
    def __init__(self):
        cascade_path = (
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )

        self.detector = cv2.CascadeClassifier(cascade_path)

        if self.detector.empty():
            raise RuntimeError("OpenCV 人脸检测器加载失败。")

    def detect(self, gray_frame):
        return self.detector.detectMultiScale(
            gray_frame,
            scaleFactor=1.15,
            minNeighbors=7,
            minSize=(80, 80)
        )