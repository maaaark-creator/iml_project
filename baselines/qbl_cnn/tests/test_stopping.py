from quickdraw.data import SketchRecord
from quickdraw.evaluate import choose_at_budget, choose_dynamic, save_case_examples


def _step(stroke, confidence):
    return {
        "label": 0,
        "predicted": 0,
        "confidence": confidence,
        "strokes_seen": stroke,
        "total_strokes": 3,
    }


def test_dynamic_stops_at_first_threshold_crossing():
    steps = [_step(1, 0.4), _step(2, 0.8), _step(3, 0.9)]
    assert choose_dynamic(steps, 0.75)["strokes_seen"] == 2


def test_dynamic_falls_back_to_final_and_budget_is_clamped():
    steps = [_step(1, 0.4), _step(2, 0.5), _step(3, 0.6)]
    assert choose_dynamic(steps, 0.95)["strokes_seen"] == 3
    assert choose_at_budget(steps, 10)["strokes_seen"] == 3


def test_case_figure_contains_early_success_and_corrected_error(tmp_path):
    drawing = [[[10, 100], [10, 100]], [[100, 200], [100, 200]]]
    records = [
        SketchRecord("a", 0, "class-a", drawing),
        SketchRecord("b", 1, "class-b", drawing),
    ]
    predictions = {
        "a": [
            {**_step(1, 0.9), "label": 0, "predicted": 0, "total_strokes": 2},
            {**_step(2, 0.9), "label": 0, "predicted": 0, "total_strokes": 2},
        ],
        "b": [
            {**_step(1, 0.9), "label": 1, "predicted": 0, "total_strokes": 2},
            {**_step(2, 0.9), "label": 1, "predicted": 1, "total_strokes": 2},
        ],
    }
    config = {
        "data": {"image_size": 64, "line_width": 3, "margin": 2, "render_scale": 2}
    }
    cases = save_case_examples(predictions, records, 0.8, config, ["class-a", "class-b"], tmp_path)
    assert len(cases["useful_early_predictions"]) == 1
    assert len(cases["premature_errors_corrected_later"]) == 1
    assert (tmp_path / "early_prediction_examples.png").exists()
