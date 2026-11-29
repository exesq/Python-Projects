import math
import random
import time

import cv2 as cv

from values import (
    GESTURE_OVERLAY_SIZE,
    HEART_DISPLAY_DURATION,
    HEART_FADE_DURATION,
)


def draw_gesture_overlay(frame, image, position, display_started):
    if display_started is None or position is None:
        return display_started

    elapsed = time.monotonic() - display_started
    if elapsed >= HEART_DISPLAY_DURATION:
        return None

    overlay_size = min(GESTURE_OVERLAY_SIZE, frame.shape[1], frame.shape[0])
    overlay = cv.resize(
        image, (overlay_size, overlay_size), interpolation=cv.INTER_AREA
    )
    center_x, center_y = position
    x = max(0, min(center_x - overlay_size // 2, frame.shape[1] - overlay_size))
    y = max(0, min(center_y - overlay_size // 2, frame.shape[0] - overlay_size))
    alpha = min(1.0, (HEART_DISPLAY_DURATION - elapsed) / HEART_FADE_DURATION)
    region = frame[y:y + overlay_size, x:x + overlay_size]
    cv.addWeighted(overlay, alpha, region, 1 - alpha, 0, region)
    return display_started


def visible_frame_bounds(frame, display_size):
    frame_height, frame_width = frame.shape[:2]
    if display_size is None:
        return 0, 0, frame_width, frame_height

    display_width, display_height = display_size
    scale = max(display_width / frame_width, display_height / frame_height)
    resized_width = int(frame_width * scale)
    resized_height = int(frame_height * scale)
    left = (resized_width - display_width) // 2
    top = (resized_height - display_height) // 2
    return (
        left / scale,
        top / scale,
        (left + display_width) / scale,
        (top + display_height) / scale,
    )


def find_overlay_position(
    frame,
    blocked_rectangles,
    occupied_rectangles,
    visible_bounds,
    current_position=None,
):
    overlay_size = min(GESTURE_OVERLAY_SIZE, frame.shape[1], frame.shape[0])
    visible_left, visible_top, visible_right, visible_bottom = visible_bounds

    def is_free(left, top, check_blocked=True):
        if not (
            min_left <= left <= max_left and min_top <= top <= max_top
        ):
            return False

        rectangle = (
            left,
            top,
            left + overlay_size,
            top + overlay_size,
        )
        margin = 8
        expanded_rectangle = (
            rectangle[0] - margin,
            rectangle[1] - margin,
            rectangle[2] + margin,
            rectangle[3] + margin,
        )
        blocked = (
            blocked_rectangles + occupied_rectangles
            if check_blocked
            else occupied_rectangles
        )
        for blocked_left, blocked_top, blocked_right, blocked_bottom in blocked:
            if not (
                expanded_rectangle[2] <= blocked_left
                or expanded_rectangle[0] >= blocked_right
                or expanded_rectangle[3] <= blocked_top
                or expanded_rectangle[1] >= blocked_bottom
            ):
                return False
        return True

    min_left = math.ceil(visible_left)
    min_top = math.ceil(visible_top)
    max_left = min(
        frame.shape[1] - overlay_size,
        math.floor(visible_right - overlay_size),
    )
    max_top = min(
        frame.shape[0] - overlay_size,
        math.floor(visible_bottom - overlay_size),
    )
    if min_left > max_left or min_top > max_top:
        return None

    if current_position is not None:
        left = current_position[0] - overlay_size // 2
        top = current_position[1] - overlay_size // 2
        if is_free(left, top, check_blocked=False):
            return current_position

    for _ in range(100):
        left = random.randint(min_left, max_left)
        top = random.randint(min_top, max_top)
        if is_free(left, top):
            occupied_rectangles.append(
                (left, top, left + overlay_size, top + overlay_size)
            )
            return left + overlay_size // 2, top + overlay_size // 2

    for top in range(min_top, max_top + 1, overlay_size // 2):
        for left in range(min_left, max_left + 1, overlay_size // 2):
            if is_free(left, top):
                occupied_rectangles.append(
                    (left, top, left + overlay_size, top + overlay_size)
                )
                return left + overlay_size // 2, top + overlay_size // 2
    return None
