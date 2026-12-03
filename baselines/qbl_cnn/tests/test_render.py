import numpy as np

from quickdraw.render import render_drawing


def test_prefix_does_not_depend_on_future_strokes():
    shared = [[[10, 100], [20, 20]]]
    drawing_a = shared + [[[200, 240], [200, 240]]]
    drawing_b = shared + [[[10, 20], [230, 220]]]
    image_a = render_drawing(drawing_a, num_strokes=1)
    image_b = render_drawing(drawing_b, num_strokes=1)
    np.testing.assert_array_equal(image_a, image_b)


def test_single_point_stroke_is_visible():
    image = render_drawing([[[128], [128]]], num_strokes=1)
    assert image.shape == (64, 64)
    assert image.max() > 0
    assert image.sum() > 0


def test_zero_prefix_is_blank():
    image = render_drawing([[[10, 20], [10, 20]]], num_strokes=0)
    assert np.count_nonzero(image) == 0

