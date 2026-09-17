from ultralytics import YOLO
import cv2
import numpy as np

import util
from sort.sort import Sort
from util import get_car, read_license_plate, write_csv

results = {}

mot_tracker = Sort()

coco_model = YOLO('yolov8n.pt')
license_plate_detector = YOLO('license_plate_detector.pt')

cap = cv2.VideoCapture('./sample2.mp4')

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

out = cv2.VideoWriter(
    'output.mp4',
    fourcc,
    cap.get(cv2.CAP_PROP_FPS),
    (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    )
)

vehicles = [2, 3, 5, 7]

frame_nmr = -1
ret = True

while ret:

    frame_nmr += 1
    ret, frame = cap.read()

    if not ret:
        break

    results[frame_nmr] = {}


    detections = coco_model(frame)[0]
    detections_ = []

    for det in detections.boxes.data.tolist():

        x1, y1, x2, y2, score, class_id = det

        if int(class_id) in vehicles:
            detections_.append([x1, y1, x2, y2, score])


    if len(detections_) > 0:
        track_ids = mot_tracker.update(np.asarray(detections_))
    else:
        track_ids = mot_tracker.update(np.empty((0, 5)))

    for track in track_ids:

        xcar1, ycar1, xcar2, ycar2, car_id = track

        cv2.rectangle(
            frame,
            (int(xcar1), int(ycar1)),
            (int(xcar2), int(ycar2)),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f'ID:{int(car_id)}',
            (int(xcar1), int(ycar1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


    license_plates = license_plate_detector(frame)[0]

    for license_plate in license_plates.boxes.data.tolist():

        x1, y1, x2, y2, score, class_id = license_plate

        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 0, 255),
            2
        )

        xcar1, ycar1, xcar2, ycar2, car_id = get_car(
            (x1, y1, x2, y2),
            track_ids
        )

        if car_id == -1:
            continue


        plate_crop = frame[
            int(y1):int(y2),
            int(x1):int(x2)
        ]

        if plate_crop.size == 0:
            continue

        license_plate_text, license_plate_text_score = read_license_plate(
            plate_crop
        )

        if license_plate_text is not None:

            cv2.putText(
                frame,
                license_plate_text,
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            results[frame_nmr][car_id] = {
                'car': {
                    'bbox': [xcar1, ycar1, xcar2, ycar2]
                },
                'license_plate': {
                    'bbox': [x1, y1, x2, y2],
                    'text': license_plate_text,
                    'bbox_score': score,
                    'text_score': license_plate_text_score
                }
            }


    out.write(frame)


write_csv(results, './test.csv')

out.release()
cap.release()

print("Done. Results saved to test.csv")
print("Video saved as output.mp4")