import pytest

from src.data.data_utils import Brushstroke, BrushstrokeTokenizer


def test_brushstroke_tokenization():
    canvas_size = 32
    brushstroke_tokenizer = BrushstrokeTokenizer(canvas_size=canvas_size, max_brush_width=6)

    brushstroke = Brushstroke(12, 23, 4, 43, length=9, color=2)
    tokens = brushstroke_tokenizer.to_tokens(brushstroke)
    assert tokens[0] == 12
    assert tokens[1] == 55
    assert tokens[2] == 67
    assert tokens[3] == 113
    assert tokens[4] == 438
    assert tokens[5] == 452

    assert brushstroke_tokenizer._get_token_start_indices() == (32, 64, 70, 430, 450)


def test_brushstroke_tokenization_for_bigger_canvas():
    canvas_size = 48
    brushstroke_tokenizer = BrushstrokeTokenizer(canvas_size=canvas_size, max_brush_width=6)

    brushstroke = Brushstroke(h_coord=12,
                              w_coord=23,
                              size=1,
                              direction=0,
                              length=9,
                              color=2)
    tokens = brushstroke_tokenizer.to_tokens(brushstroke)
    assert tokens[0] == 12
    assert tokens[1] == 71
    assert tokens[2] == 96
    assert tokens[3] == 102

    brushstroke2 = Brushstroke(h_coord=12,
                               w_coord=23,
                               size=1,
                               direction=359,
                               length=1,
                               color=2)
    tokens = brushstroke_tokenizer.to_tokens(brushstroke2)
    assert tokens[0] == 12
    assert tokens[1] == 71
    assert tokens[2] == 96
    assert tokens[3] == 461
    assert tokens[4] == 462

    brushstroke3 = Brushstroke(h_coord=12,
                               w_coord=23,
                               size=1,
                               direction=359,
                               length=20,
                               color=2)
    tokens = brushstroke_tokenizer.to_tokens(brushstroke3)
    assert tokens[0] == 12
    assert tokens[1] == 71
    assert tokens[2] == 96
    assert tokens[3] == 461
    assert tokens[4] == 481
    assert tokens[5] == 484


def test_brushstroke_tokenization_for_bigger_canvas_incorrect_size():
    canvas_size = 48
    brushstroke_tokenizer = BrushstrokeTokenizer(canvas_size=canvas_size, max_brush_width=7)

    with pytest.raises(ValueError, match="Brushstroke size must be greater than 0"):
        brushstroke_tokenizer.to_tokens(Brushstroke(
            h_coord=12,
            w_coord=23,
            size=0,
            direction=43,
            length=9,
            color=2)
        )

    with pytest.raises(ValueError, match="Brushstroke size must not exceed 7"):
        brushstroke_tokenizer.to_tokens(Brushstroke(
            h_coord=12,
            w_coord=23,
            size=8,
            direction=43,
            length=9,
            color=2)
        )

    with pytest.raises(ValueError, match="Brushstroke length must not exceed 20"):
        brushstroke_tokenizer.to_tokens(Brushstroke(
            h_coord=12,
            w_coord=23,
            size=7,
            direction=43,
            length=21,
            color=2)
        )

    with pytest.raises(ValueError, match="Incorrect color. Should be within range \[0, 47\]"):
        brushstroke_tokenizer.to_tokens(Brushstroke(
            h_coord=12,
            w_coord=23,
            size=7,
            direction=43,
            length=20,
            color=48)
        )


def test_brushstroke_tokenization_for_incorrect_coordinates():
    """Raise error on incorrect input"""
    canvas_size = 32
    brushstroke_tokenizer = BrushstrokeTokenizer(canvas_size=canvas_size, max_brush_width=6)

    brushstroke_out_of_bounds = Brushstroke(33, 23, 4, 43, length=9, color=2)
    with pytest.raises(ValueError, match="Incorrect y position. Should be within range \[0, 31\]"):
        brushstroke_tokenizer.to_tokens(brushstroke_out_of_bounds)


def test_brushstroke_tokenization_for_incorrect_x_coordinates():
    """Raise error on incorrect input (different canvas size)"""

    brushstroke_tokenizer = BrushstrokeTokenizer(canvas_size=50, max_brush_width=6)
    brushstroke_out_of_bounds = Brushstroke(32, 59, 4, 43, length=9, color=2)
    with pytest.raises(ValueError, match="Incorrect x position. Should be within range \[0, 49\]"):
        brushstroke_tokenizer.to_tokens(brushstroke_out_of_bounds)
