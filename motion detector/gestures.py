import math


def heart_hands(hands):
    for index, first_hand in enumerate(hands):
        for second_hand in hands[index + 1:]:
            left, right = sorted(
                (first_hand, second_hand),
                key=lambda hand: hand[0].x,
            )
            hand_size = sum(
                math.hypot(hand[9].x - hand[0].x, hand[9].y - hand[0].y)
                for hand in (left, right)
            ) / 2
            if hand_size == 0:
                continue

            index_gap = math.hypot(
                left[8].x - right[8].x,
                left[8].y - right[8].y,
            )
            thumb_gap = math.hypot(
                left[4].x - right[4].x,
                left[4].y - right[4].y,
            )
            index_y = (left[8].y + right[8].y) / 2
            thumb_y = (left[4].y + right[4].y) / 2
            if (
                index_gap < hand_size
                and thumb_gap < hand_size
                and index_y < thumb_y + hand_size * 0.2
            ):
                return left, right
    return None


def heart_gesture(hands):
    return heart_hands(hands) is not None


def peace_gesture(hand):
    if len(hand) < 21:
        return False

    return (
        hand[12].y < hand[10].y
        and hand[8].y < hand[6].y
        and hand[16].y > hand[14].y
        and hand[20].y > hand[18].y
    )


def rock_and_roll_gesture(hand):
    if len(hand) < 21:
        return False

    return (
        hand[8].y < hand[6].y
        and hand[12].y > hand[10].y
        and hand[16].y > hand[14].y
        and hand[20].y < hand[18].y
    )


def shaka_gesture(hand):
    if len(hand) < 21:
        return False

    hand_size = math.hypot(hand[9].x - hand[0].x, hand[9].y - hand[0].y)
    thumb_spread = math.hypot(hand[4].x - hand[5].x, hand[4].y - hand[5].y)
    return (
        hand_size > 0
        and thumb_spread > hand_size * 0.5
        and all(
            math.hypot(hand[tip].x - hand[0].x, hand[tip].y - hand[0].y)
            < math.hypot(hand[pip].x - hand[0].x, hand[pip].y - hand[0].y)
            for tip, pip in ((8, 6), (12, 10), (16, 14))
        )
        and math.hypot(hand[20].x - hand[0].x, hand[20].y - hand[0].y)
        > math.hypot(hand[18].x - hand[0].x, hand[18].y - hand[0].y)
    )


def shush_gesture(hand, lip_x=None, lip_y=None, face_height=None):
    if len(hand) < 21:
        return False

    finger_up = (
        hand[8].y < hand[6].y
        and hand[12].y > hand[10].y
        and hand[16].y > hand[14].y
        and hand[20].y > hand[18].y
    )
    if not finger_up or lip_x is None or lip_y is None or face_height is None:
        return False

    return (
        math.hypot(hand[8].x - lip_x, hand[8].y - lip_y)
        <= face_height * 0.18
    )


def thumbs_up_gesture(hand):
    if len(hand) < 21:
        return False

    hand_size = math.hypot(hand[9].x - hand[0].x, hand[9].y - hand[0].y)
    if hand_size == 0:
        return False

    thumb_rise = hand[2].y - hand[4].y
    return (
        thumb_rise > 0
        and abs(hand[4].x - hand[2].x) <= thumb_rise * 0.35
        and hand[4].y < hand[0].y
        and math.hypot(hand[4].x - hand[0].x, hand[4].y - hand[0].y)
        > math.hypot(hand[3].x - hand[0].x, hand[3].y - hand[0].y)
        and math.hypot(hand[4].x - hand[5].x, hand[4].y - hand[5].y)
        > hand_size * 0.5
        and all(
            math.hypot(hand[tip].x - hand[0].x, hand[tip].y - hand[0].y)
            < math.hypot(hand[pip].x - hand[0].x, hand[pip].y - hand[0].y)
            for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
        )
    )

