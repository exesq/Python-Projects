import math
import time
from pathlib import Path
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO
from gender_classifier import GenderClassifier
from gestures import (
    heart_hands,
    heart_gesture,
    peace_gesture,
    rock_and_roll_gesture,
    shaka_gesture,
    shush_gesture,
    thumbs_up_gesture,
)
from overlays import (
    draw_gesture_overlay,
    find_overlay_position,
    visible_frame_bounds,
)
from values import (
    BOX_COLORS,
    BOX_THICKNESS,
    FACE_DETECTOR_MODEL_FILE,
    GENDER_CLASSIFIER_MODEL_FILE,
    GESTURE_CONFIRMATION_FRAMES,
    GESTURE_OVERLAY_SIZE,
    HAND_LANDMARKER_MODEL_FILE,
    HEART_GESTURE_CONFIRMATION_FRAMES,
    HEART_IMAGE_FILE,
    MAX_GESTURE_PEOPLE,
    PEACE_IMAGE_FILE,
    PERSON_LABEL,
    PERSON_LABEL_FONT_SCALE,
    PERSON_LABEL_PADDING,
    PERSON_LABEL_TEXT_COLOR,
    PERSON_LABEL_THICKNESS,
    ROCK_AND_ROLL_IMAGE_FILE,
    SHAKA_IMAGE_FILE,
    SHAKA_GESTURE_CONFIRMATION_FRAMES,
    SHUSH_IMAGE_FILE,
    TRACK_COLOR_REUSE_IOU,
    TRACK_STATE_MAX_AGE,
    THUMBS_UP_IMAGE_FILE,
    YOLO_CONFIDENCE,
    YOLO_IMAGE_SIZE,
    YOLO_MIN_TRACK_HITS,
    YOLO_MODEL_FILE,
)

class PersonTracker:
    heart_gesture = staticmethod(heart_gesture)
    peace_gesture = staticmethod(peace_gesture)
    rock_and_roll_gesture = staticmethod(rock_and_roll_gesture)
    shaka_gesture = staticmethod(shaka_gesture)
    shush_gesture = staticmethod(shush_gesture)
    thumbs_up_gesture = staticmethod(thumbs_up_gesture)

    def __init__(self):
        hand = Path(__file__).with_name(HAND_LANDMARKER_MODEL_FILE)
        if not hand.is_file():
            raise FileNotFoundError(
                f'MediaPipe hand model not found: {hand}.'
            )
        self.model = YOLO(str(Path(__file__).with_name(YOLO_MODEL_FILE)))
        gender_model = Path(__file__).with_name(GENDER_CLASSIFIER_MODEL_FILE)
        if not gender_model.is_file():
            raise FileNotFoundError(
                f'Gender classifier model not found: {gender_model}'
            )
        self.gender_model = YOLO(str(gender_model))
        face_model = Path(__file__).with_name(FACE_DETECTOR_MODEL_FILE)
        if not face_model.is_file():
            raise FileNotFoundError(
                f'Face detector model not found: {face_model}'
            )
        self.gender_classifier = GenderClassifier(face_model, self.gender_model)
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(hand)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=MAX_GESTURE_PEOPLE * 2,
        )
        self.hand_detector = vision.HandLandmarker.create_from_options(options)
        self.colors = {}
        self.track_states = {}
        self.frame_number = 0
        self.gesture_states = {}
        self.gesture_confirmation_frames = {}
        self.gender_labels = {}

        images = Path(__file__).parent / 'images'
        heart_image = images / HEART_IMAGE_FILE
        self.heart_image = cv.imread(str(heart_image), cv.IMREAD_COLOR)

        if self.heart_image is None:
            raise FileNotFoundError(f'Could not load heart image: {heart_image}')

        peace_image = images / PEACE_IMAGE_FILE
        self.peace_image = cv.imread(str(peace_image), cv.IMREAD_COLOR)

        if self.peace_image is None:
            raise FileNotFoundError(f'Could not load peace image: {peace_image}')

        rock_and_roll_image = images / ROCK_AND_ROLL_IMAGE_FILE
        self.rock_and_roll_image = cv.imread(str(rock_and_roll_image), cv.IMREAD_COLOR)
        if self.rock_and_roll_image is None:
            raise FileNotFoundError(
                f'Could not load rock and roll image: {rock_and_roll_image}'
            )

        surf_boy_image = images / SHAKA_IMAGE_FILE
        self.surf_boy_image = cv.imread(str(surf_boy_image), cv.IMREAD_COLOR)
        if self.surf_boy_image is None:
            raise FileNotFoundError(f'Could not load surf boy image: {surf_boy_image}')

        shush_image = images / SHUSH_IMAGE_FILE
        self.shush_image = cv.imread(str(shush_image), cv.IMREAD_COLOR)
        if self.shush_image is None:
            raise FileNotFoundError(f'Could not load shush image: {shush_image}')

        thumbs_up_image = images / THUMBS_UP_IMAGE_FILE
        self.thumbs_up_image = cv.imread(str(thumbs_up_image), cv.IMREAD_COLOR)
        if self.thumbs_up_image is None:
            raise FileNotFoundError(
                f'Could not load thumbs up image: {thumbs_up_image}'
            )

    @staticmethod
    def _gesture_confirmation_count(detected, previous_count):
        return (
            min(previous_count + 1, GESTURE_CONFIRMATION_FRAMES)
            if detected
            else 0
        )

    @staticmethod
    def _person_for_hand(hand, people, frame_width, frame_height):
        palm_x = (hand[0].x + hand[9].x) * frame_width / 2
        palm_y = (hand[0].y + hand[9].y) * frame_height / 2
        matches = []
        for _, person_key, (x1, y1, x2, y2) in people:
            person_height = y2 - y1
            if person_height <= 0:
                continue

            distance_x = max(x1 - palm_x, 0, palm_x - x2)
            distance_y = max(y1 - palm_y, 0, palm_y - y2)
            distance = math.hypot(distance_x, distance_y)
            if distance <= person_height * 0.5:
                matches.append(
                    (
                        distance / person_height,
                        (x2 - x1) * person_height,
                        person_key,
                    )
                )
        return min(matches)[2] if matches else None

    def _find_face(self, frame, bounds):
        return self.gender_classifier.find_face(frame, bounds)

    def _classify_gender(self, frame, bounds):
        return self.gender_classifier.classify(frame, bounds)

    def _update_gender_labels(self, frame, people):
        self.gender_labels = self.gender_classifier.update_labels(
            frame,
            people,
            self.frame_number,
            self.gender_labels,
        )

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

    def detect(self, frame, display_size=None):
        results = self.model.track(
            frame,
            persist=True,
            imgsz=YOLO_IMAGE_SIZE,
            conf=YOLO_CONFIDENCE,
            verbose=False,
        )
        detections = []
        fallback_indices = {}
        person_candidates = []
        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
                fallback_index = fallback_indices.get(class_id, 0)
                fallback_indices[class_id] = fallback_index + 1
                track_id = (
                    int(box.id[0].item()) if box.id is not None else fallback_index
                )
                color_key = class_id, track_id
                bounds = x1, y1, x2, y2
                detections.append((color_key, class_id, bounds))
                if class_id == 0:
                    person_candidates.append(
                        (float(box.conf[0].item()), color_key, bounds)
                    )

        person_candidates.sort(key=lambda person: person[0], reverse=True)
        people = person_candidates[:MAX_GESTURE_PEOPLE]
        annotated_frame = frame.copy()
        self.frame_number += 1
        self._update_gender_labels(frame, people)

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = time.monotonic_ns() // 1_000_000
        hand_result = self.hand_detector.detect_for_video(mp_frame, timestamp_ms)

        hands = hand_result.hand_landmarks
        frame_height, frame_width = frame.shape[:2]
        visible_bounds = visible_frame_bounds(frame, display_size)
        hands_by_person = {person[1]: [] for person in people}
        for hand in hands:
            if len(hand) < 21:
                continue

            person_key = self._person_for_hand(
                hand, people, frame_width, frame_height
            )
            if person_key is not None:
                hands_by_person[person_key].append(hand)

        current_person_keys = set(hands_by_person)
        self.gesture_states = {
            key: state
            for key, state in self.gesture_states.items()
            if key[0] in current_person_keys
        }
        self.gesture_confirmation_frames = {
            key: count
            for key, count in self.gesture_confirmation_frames.items()
            if key[0] in current_person_keys
        }

        blocked_rectangles = []
        occupied_overlay_rectangles = []
        for _, person_key, person_bounds in people:
            x1, y1, x2, y2 = person_bounds
            blocked_rectangles.append(
                (
                    x1 - BOX_THICKNESS,
                    y1 - BOX_THICKNESS,
                    x2 + BOX_THICKNESS,
                    y1 + BOX_THICKNESS,
                )
            )
            blocked_rectangles.append(
                (
                    x1 - BOX_THICKNESS,
                    y2 - BOX_THICKNESS,
                    x2 + BOX_THICKNESS,
                    y2 + BOX_THICKNESS,
                )
            )
            blocked_rectangles.append(
                (
                    x1 - BOX_THICKNESS,
                    y1 - BOX_THICKNESS,
                    x1 + BOX_THICKNESS,
                    y2 + BOX_THICKNESS,
                )
            )
            blocked_rectangles.append(
                (
                    x2 - BOX_THICKNESS,
                    y1 - BOX_THICKNESS,
                    x2 + BOX_THICKNESS,
                    y2 + BOX_THICKNESS,
                )
            )

            label = self.gender_labels.get(person_key, (None,))[0] or PERSON_LABEL
            font = cv.FONT_HERSHEY_SIMPLEX
            (text_width, text_height), baseline = cv.getTextSize(
                label,
                font,
                PERSON_LABEL_FONT_SCALE,
                PERSON_LABEL_THICKNESS,
            )
            label_width = text_width + PERSON_LABEL_PADDING * 2
            label_height = text_height + baseline + PERSON_LABEL_PADDING * 2
            label_x = max(
                0,
                min(x1, frame.shape[1] - label_width),
            )
            label_y = max(0, y1 - label_height)
            blocked_rectangles.append(
                (
                    label_x,
                    label_y,
                    label_x + label_width,
                    label_y + label_height,
                )
            )

            face = self._find_face(frame, person_bounds)
            if face is not None:
                face_x, face_y, face_width, face_height = face
                person_x1, person_y1, _, _ = person_bounds
                blocked_rectangles.append(
                    (
                        person_x1 + face_x,
                        person_y1 + face_y,
                        person_x1 + face_x + face_width,
                        person_y1 + face_y + face_height,
                    )
                )

        overlay_size = min(GESTURE_OVERLAY_SIZE, frame_width, frame_height)
        for _, started, position in self.gesture_states.values():
            if started is not None and position is not None:
                left = position[0] - overlay_size // 2
                top = position[1] - overlay_size // 2
                occupied_overlay_rectangles.append(
                    (left, top, left + overlay_size, top + overlay_size)
                )

        for _, person_key, person_bounds in people:
            person_hands = hands_by_person[person_key]
            heart_pair = heart_hands(person_hands)
            heart_detected = heart_pair is not None
            if heart_detected:
                shaka_state_key = person_key, 'shaka'
                self.gesture_states.pop(shaka_state_key, None)
                self.gesture_confirmation_frames.pop(shaka_state_key, None)
            heart_position = None
            if heart_pair is not None:
                left, right = heart_pair
                heart_position = (
                    int(
                        (left[4].x + right[4].x + left[8].x + right[8].x)
                        * frame_width
                        / 4
                    ),
                    int(
                        (left[4].y + right[4].y + left[8].y + right[8].y)
                        * frame_height
                        / 4
                    ),
                )

            peace_hand = next(
                (hand for hand in person_hands if peace_gesture(hand)),
                None,
            )
            peace_detected = peace_hand is not None
            peace_position = None
            if peace_hand is not None:
                peace_position = (
                    int((peace_hand[8].x + peace_hand[12].x) * frame_width / 2),
                    int((peace_hand[8].y + peace_hand[12].y) * frame_height / 2),
                )

            rock_and_roll_hand = next(
                (hand for hand in person_hands if rock_and_roll_gesture(hand)),
                None,
            )
            rock_and_roll_position = None
            if rock_and_roll_hand is not None:
                rock_and_roll_position = (
                    int(
                        (rock_and_roll_hand[8].x + rock_and_roll_hand[20].x)
                        * frame_width
                        / 2
                    ),
                    int(
                        (rock_and_roll_hand[8].y + rock_and_roll_hand[20].y)
                        * frame_height
                        / 2
                    ),
                )

            shaka_hand = next(
                (
                    hand for hand in person_hands
                    if not heart_detected and shaka_gesture(hand)
                ),
                None,
            )
            shaka_position = None
            if shaka_hand is not None:
                shaka_position = (
                    int((shaka_hand[4].x + shaka_hand[20].x) * frame_width / 2),
                    int((shaka_hand[4].y + shaka_hand[20].y) * frame_height / 2),
                )

            shush_hand = None
            shush_position = None
            face = self._find_face(frame, person_bounds)
            if face is not None:
                face_x, face_y, face_width, face_height = face
                person_x1, person_y1, _, _ = person_bounds
                lip_x = (person_x1 + face_x + face_width / 2) / frame_width
                lip_y = (person_y1 + face_y + face_height * 0.68) / frame_height
                shush_hand = next(
                    (
                        hand
                        for hand in person_hands
                        if shush_gesture(
                            hand,
                            lip_x,
                            lip_y,
                            face_height / frame_height,
                        )
                    ),
                    None,
                )
            if shush_hand is not None:
                shush_position = (
                    int((shush_hand[4].x + shush_hand[8].x) * frame_width / 2),
                    int((shush_hand[4].y + shush_hand[8].y) * frame_height / 2),
                )

            thumbs_up_hand = next(
                (hand for hand in person_hands if thumbs_up_gesture(hand)),
                None,
            )
            thumbs_up_position = None
            if thumbs_up_hand is not None:
                thumbs_up_position = (
                    int((thumbs_up_hand[4].x + thumbs_up_hand[2].x) * frame_width / 2),
                    int((thumbs_up_hand[4].y + thumbs_up_hand[2].y) * frame_height / 2),
                )
                thumbs_up_blocked_rectangles = blocked_rectangles + [
                    (
                        int(min(point.x for point in thumbs_up_hand) * frame_width),
                        int(min(point.y for point in thumbs_up_hand) * frame_height),
                        int(max(point.x for point in thumbs_up_hand) * frame_width),
                        int(max(point.y for point in thumbs_up_hand) * frame_height),
                    )
                ]
            else:
                thumbs_up_blocked_rectangles = blocked_rectangles

            for name, image, detected, position in (
                ('heart', self.heart_image, heart_detected, heart_position),
                ('peace', self.peace_image, peace_detected, peace_position),
                (
                    'rock_and_roll',
                    self.rock_and_roll_image,
                    rock_and_roll_hand is not None,
                    rock_and_roll_position,
                ),
                ('shaka', self.surf_boy_image, shaka_hand is not None, shaka_position),
                ('shush', self.shush_image, shush_hand is not None, shush_position),
                (
                    'thumbs_up',
                    self.thumbs_up_image,
                    thumbs_up_hand is not None,
                    thumbs_up_position,
                ),
            ):
                state_key = person_key, name
                active, started, display_position = self.gesture_states.get(
                    state_key, (False, None, None)
                )
                confirmation_frames = self._gesture_confirmation_count(
                    detected,
                    self.gesture_confirmation_frames.get(state_key, 0),
                )
                if confirmation_frames:
                    self.gesture_confirmation_frames[state_key] = confirmation_frames
                else:
                    self.gesture_confirmation_frames.pop(state_key, None)

                required_frames = (
                    HEART_GESTURE_CONFIRMATION_FRAMES
                    if name == 'heart'
                    else SHAKA_GESTURE_CONFIRMATION_FRAMES
                    if name == 'shaka'
                    else GESTURE_CONFIRMATION_FRAMES
                )
                confirmed = confirmation_frames >= required_frames
                if confirmed:
                    if not active:
                        started = time.monotonic()
                        display_position = find_overlay_position(
                            annotated_frame,
                            (
                                thumbs_up_blocked_rectangles
                                if name == 'thumbs_up'
                                else blocked_rectangles
                            ),
                            occupied_overlay_rectangles,
                            visible_bounds,
                        )
                active = confirmed

                if started is not None:
                    started = draw_gesture_overlay(
                        annotated_frame,
                        image,
                        display_position,
                        started,
                    )
                    if started is None:
                        display_position = None

                if not active and started is None:
                    self.gesture_states.pop(state_key, None)
                else:
                    self.gesture_states[state_key] = (
                        active,
                        started,
                        display_position,
                    )

        current_keys = {detection[0] for detection in detections}
        self.track_states = {
            key: state
            for key, state in self.track_states.items()
            if self.frame_number - state[2] <= TRACK_STATE_MAX_AGE
        }
        matched_previous_keys = set()
        visible_detections = []

        for color_key, class_id, bounds in detections:
            state = self.track_states.get(color_key)
            if state is None:
                match = max(
                    (
                        (self.box_iou(bounds, previous[0]), key, previous)
                        for key, previous in self.track_states.items()
                        if key not in current_keys
                        and key not in matched_previous_keys
                        and key[0] == class_id
                    ),
                    key=lambda item: item[0],
                    default=None,
                )
                if match is not None and match[0] > TRACK_COLOR_REUSE_IOU:
                    _, previous_key, state = match
                    matched_previous_keys.add(previous_key)
                    self.colors[color_key] = state[1]
                    del self.track_states[previous_key]
                else:
                    color = self.colors.setdefault(
                        color_key,
                        BOX_COLORS[len(self.colors) % len(BOX_COLORS)],
                    )
                    state = bounds, color, self.frame_number - 1, 0, False

            _, color, last_seen, previous_hits, was_confirmed = state
            consecutive = last_seen == self.frame_number - 1
            hits = previous_hits + 1 if consecutive else 1
            confirmed = (
                was_confirmed and consecutive
                or hits >= YOLO_MIN_TRACK_HITS
            )
            self.track_states[color_key] = (
                bounds, color, self.frame_number, hits, confirmed
            )
            if confirmed:
                visible_detections.append((color_key, class_id, bounds, color))

        for color_key, class_id, (x1, y1, x2, y2), color in visible_detections:
            cv.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                color,
                BOX_THICKNESS,
            )

            if class_id == 0:
                label = self.gender_labels.get(color_key, (None,))[0] or PERSON_LABEL
                font = cv.FONT_HERSHEY_SIMPLEX
                (text_width, text_height), baseline = cv.getTextSize(
                    label, font, PERSON_LABEL_FONT_SCALE, PERSON_LABEL_THICKNESS
                )
                label_width = text_width + PERSON_LABEL_PADDING * 2
                label_height = text_height + baseline + PERSON_LABEL_PADDING * 2
                frame_width = annotated_frame.shape[1]
                label_x = max(0, min(x1, frame_width - label_width))
                label_y = max(0, y1 - label_height)

                cv.rectangle(
                    annotated_frame,
                    (label_x, label_y),
                    (label_x + label_width, label_y + label_height),
                    color,
                    -1,
                )
                cv.putText(
                    annotated_frame,
                    label,
                    (
                        label_x + PERSON_LABEL_PADDING,
                        label_y + PERSON_LABEL_PADDING + text_height,
                    ),
                    font,
                    PERSON_LABEL_FONT_SCALE,
                    PERSON_LABEL_TEXT_COLOR,
                    PERSON_LABEL_THICKNESS,
                    cv.LINE_AA,
                )
        return annotated_frame