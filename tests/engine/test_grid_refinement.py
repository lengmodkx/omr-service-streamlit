import cv2
import numpy as np

from omr_service.engine.standard_template import StandardTemplate


def _axis_y_cfg(num_q=3):
    return {
        "x1": 50, "y1": 20, "x2": 180, "y2": 140,
        "start_q": 9, "num_q": num_q, "num_options": 4,
        "option_axis": "y", "reverse_q": False, "page_index": 0,
    }


def _card_with_printed_columns_and_border():
    img = np.full((180, 240), 240, dtype=np.uint8)
    # 三列气泡实际位于 x=70..79 / 90..99 / 110..119，框 x=50..180 左右均有留白
    for col_x in (70, 90, 110):
        for row_y in (30, 58, 86, 114):
            # 模拟印刷轮廓/填涂的暗带：不是纯黑，投影均值远低于边框线
            cv2.rectangle(img, (col_x, row_y), (col_x + 9, row_y + 11), 95, -1)
    # 框内右侧有一条真实的竖向边框线（旧均匀切分/朴素投影都可能把它当气泡列）
    cv2.rectangle(img, (155, 20), (157, 139), 0, -1)
    return img


def test_axis_y_columns_follow_printed_ink_projection_not_uniform_split():
    cfg = _axis_y_cfg()
    img = _card_with_printed_columns_and_border()
    bubbles = StandardTemplate._generate_grid(cfg)

    StandardTemplate._refine_option_axis_y_columns(img, cfg, bubbles)

    xs = {b["q"]: b["x"] for b in bubbles if b["opt"] == "A"}
    assert xs[9] == 74
    assert xs[10] == 94
    assert xs[11] == 114
    # 与旧均匀切分明显不同：最后一列真实位置约114，而不是框内均匀切分的158
    assert abs(xs[11] - 158) > 20


def test_axis_y_columns_fallback_when_no_clear_ink_columns():
    cfg = _axis_y_cfg()
    blank = np.full((180, 240), 245, dtype=np.uint8)
    bubbles = StandardTemplate._generate_grid(cfg)
    before = [b["x"] for b in bubbles]

    StandardTemplate._refine_option_axis_y_columns(blank, cfg, bubbles)

    assert [b["x"] for b in bubbles] == before


def test_axis_y_columns_respect_reverse_question_order():
    cfg = _axis_y_cfg()
    cfg["reverse_q"] = True
    img = _card_with_printed_columns_and_border()
    bubbles = StandardTemplate._generate_grid(cfg)

    StandardTemplate._refine_option_axis_y_columns(img, cfg, bubbles)

    xs = {b["q"]: b["x"] for b in bubbles if b["opt"] == "A"}
    # 倒序时 Q9 在最右列、Q11 在最左列
    assert xs[9] == 114
    assert xs[10] == 94
    assert xs[11] == 74
