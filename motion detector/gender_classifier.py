import cv2 as cv

from values import (
    FEMALE_LABEL,
    GENDER_MIN_CONFIDENCE,
    GENDER_RECHECK_INTERVAL,
    MALE_LABEL,
    TRACK_COLOR_REUSE_IOU,
    TRACK_STATE_MAX_AGE,
)


class GenderClassifier:
    def __init__(self, face_detector, gender_model):
        self.face_detector = cv.CascadeClassifier(str(face_detector))
        if self.face_detector.empty():
            raise RuntimeError(
                f'Could not load face detector model: {face_detector}'
            )
        self.gender_model = gender_model

    def find_face(self, frame, bounds):
        x1, y1, x2, y2 = bounds
        person_crop = frame[y1:y2, x1:x2]
        if person_crop.size == 0:
            return None

        gray_crop = cv.cvtColor(person_crop, cv.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray_crop,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )
        if len(faces) == 0:
            return None

        return max(faces, key=lambda face: face[2] * face[3])

    def classify(self, frame, bounds):
        face = self.find_face(frame, bounds)
        if face is None:
            return None

        face_x, face_y, face_width, face_height = face
        x1, y1, x2, y2 = bounds
        person_crop = frame[y1:y2, x1:x2]
        face_crop = person_crop[
            face_y:face_y + face_height,
            face_x:face_x + face_width,
        ]
        prediction = self.gender_model.predict(
            face_crop, imgsz=224, verbose=False
        )[0]
        if prediction.probs.top1conf.item() < GENDER_MIN_CONFIDENCE:
            return None

        gender = prediction.names[prediction.probs.top1].lower()
        return {'male': MALE_LABEL, 'female': FEMALE_LABEL}.get(gender)

    @staticmethod
    def box_iou(first, second):
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        first_area = (first[2] - first[0]) * (first[3] - first[1])
        second_area = (second[2] - second[0]) * (second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union else 0.0

    def update_labels(self, frame, people, frame_number, gender_labels):
        current_person_keys = {person[1] for person in people}
        gender_labels = {
            key: state
            for key, state in gender_labels.items()
            if frame_number - state[2] <= TRACK_STATE_MAX_AGE
        }

        for _, person_key, bounds in people:
            cached = gender_labels.get(person_key)
            if cached is None:
                match = max(
                    (
                        (self.box_iou(bounds, state[3]), key, state)
                        for key, state in gender_labels.items()
                        if key not in current_person_keys
                        and key[0] == person_key[0]
                    ),
                    key=lambda candidate: candidate[0],
                    default=None,
                )
                if match is not None and match[0] > TRACK_COLOR_REUSE_IOU:
                    _, previous_key, cached = match
                    del gender_labels[previous_key]

            if cached is None:
                label = None
                last_checked = frame_number - GENDER_RECHECK_INTERVAL
            else:
                label, last_checked = cached[:2]

            if (
                label is None
                and frame_number - last_checked >= GENDER_RECHECK_INTERVAL
            ):
                label = self.classify(frame, bounds)
                last_checked = frame_number

            gender_labels[person_key] = (
                label,
                last_checked,
                frame_number,
                bounds,
            )

        return gender_labels
