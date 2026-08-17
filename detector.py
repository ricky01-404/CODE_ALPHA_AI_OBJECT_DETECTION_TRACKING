from ultralytics import YOLO
import cv2


class ObjectDetector:

    def __init__(self, model_path="yolo11n.pt"):
        """
        Initialize the YOLO object detection model.
        """

        self.model = YOLO(model_path)

    def detect(self, frame, confidence=0.5):
        """
        Detect objects in a single image/video frame.

        Parameters:
            frame: OpenCV image/frame
            confidence: Minimum detection confidence

        Returns:
            Annotated frame
            Detection information
        """

        results = self.model(
            frame,
            conf=confidence,
            verbose=False
        )

        annotated_frame = results[0].plot()

        detections = []

        boxes = results[0].boxes

        if boxes is not None:

            for box in boxes:

                class_id = int(
                    box.cls[0].item()
                )

                confidence_score = float(
                    box.conf[0].item()
                )

                class_name = self.model.names[
                    class_id
                ]

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                detections.append({

                    "class_id": class_id,

                    "class_name": class_name,

                    "confidence": confidence_score,

                    "bbox": (
                        x1,
                        y1,
                        x2,
                        y2
                    )

                })

        return annotated_frame, detections