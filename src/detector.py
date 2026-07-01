import os
import cv2
from ultralytics import YOLO


class FishDetector:

    def __init__(self, model_path="models/best.pt", output_dir="outputs"):

        self.model = YOLO(model_path)
        self.output_dir = output_dir

        os.makedirs(output_dir, exist_ok=True)

    def detect(self, image_path):

        image = cv2.imread(image_path)

        results = self.model.predict(
            source=image,
            conf=0.10,
            save=False,
            verbose=False
        )

        annotated = image.copy()

        detections = []

        fish_id = 1

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].cpu().numpy()
                )

                confidence = float(box.conf)

                crop = image[y1:y2, x1:x2]

                crop_path = os.path.join(
                    self.output_dir,
                    f"fish_{fish_id}.jpg"
                )

                cv2.imwrite(crop_path, crop)

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0,255,0),
                    2
                )

                cv2.putText(
                    annotated,
                    f"Fish {fish_id}",
                    (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,0),
                    2
                )

                detections.append({

                    "id": fish_id,

                    "crop_path": crop_path,

                    "bbox": [x1, y1, x2, y2],

                    "confidence": confidence

                })

                fish_id += 1

        output_image = os.path.join(
            self.output_dir,
            "detected_image.jpg"
        )

        cv2.imwrite(
            output_image,
            annotated
        )

        return detections