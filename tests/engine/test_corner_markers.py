import cv2
import numpy as np

from omr_service.engine.standard_template import StandardTemplate


def _blank_card(height=800, width=1200):
    return np.full((height, width), 240, dtype=np.uint8)


def test_find_corner_markers_tolerates_light_bottom_left_marker_and_handwriting_blob():
    """浅色定位块（灰度约150）+ 右上角较大手写墨迹：仍应准确找到四个定位块。

    旧实现固定阈值80会漏掉浅色左下角返回None（跳过单应对齐）；
    且按面积最大选右上角时会被更大的手写墨迹误导。
    """
    gray = _blank_card()
    # 四个真实定位块：左下角较浅（灰度150），其余较深
    cv2.rectangle(gray, (50, 40), (82, 64), 25, -1)       # TL 中心约 (66, 52)
    cv2.rectangle(gray, (1120, 35), (1152, 59), 25, -1)   # TR 中心约 (1136, 47)
    cv2.rectangle(gray, (1115, 740), (1147, 764), 25, -1) # BR 中心约 (1131, 752)
    cv2.rectangle(gray, (52, 742), (84, 766), 150, -1)    # BL 中心约 (68, 754)
    # 右上区域一块更大的手写演算墨迹（面积远大于定位块，但离角点更远）
    cv2.rectangle(gray, (900, 150), (1010, 235), 25, -1)

    corners = StandardTemplate._find_corner_markers(gray)

    assert corners is not None
    expected = [(66, 52), (1136, 47), (1131, 752), (68, 754)]
    for got, want in zip(corners, expected):
        assert abs(float(got[0]) - want[0]) <= 1.0
        assert abs(float(got[1]) - want[1]) <= 1.0


def test_find_corner_markers_returns_none_when_a_corner_is_missing():
    gray = _blank_card()
    cv2.rectangle(gray, (50, 40), (82, 64), 25, -1)
    cv2.rectangle(gray, (1120, 35), (1152, 59), 25, -1)
    cv2.rectangle(gray, (1115, 740), (1147, 764), 25, -1)
    # 故意不画左下角
    assert StandardTemplate._find_corner_markers(gray) is None
