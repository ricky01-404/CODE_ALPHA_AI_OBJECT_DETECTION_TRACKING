from ultralytics import YOLO


class ObjectTracker:

    def __init__(self, model_path="yolo11n.pt"):
        """
        Initialize YOLO model for object tracking.
        """

        self.model = YOLO(model_path)

    def track(self, frame, confidence=0.5):
        """
        Track objects in a video frame using ByteTrack.

        Returns:
            annotated_frame
            tracking information
        """

        results = self.model.track(
            frame,
            conf=confidence,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        annotated_frame = results[0].plot()

        tracks = []

        boxes = results[0].boxes

        if boxes is None:
            return annotated_frame, tracks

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

            # Tracking ID
            track_id = None

            if box.id is not None:

                track_id = int(
                    box.id[0].item()
                )

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            tracks.append({

                "track_id": track_id,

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

        return annotated_frame, tracks