import unittest

from PIL import ImageChops

from src.data.augment import apply_geometry, make_augmented_view
from src.data.render import iter_prefix_images


class StrokeAugmentationTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "key_id": "example-parent", "word": "bicycle", "label_id": 2,
            "split": "model_train",
            "drawing": [[[i*10,i*10+5],[i*10,i*10+5]] for i in range(15)],
        }

    def test_drop_all_preserves_first_stroke_and_parent(self):
        view = make_augmented_view(self.record, drop_fraction=1, geometric_augmentation=False)
        self.assertEqual(view["drawing"], [self.record["drawing"][0]])
        self.assertEqual(view["parent_key_id"], self.record["key_id"])
        self.assertEqual(view["label_id"], self.record["label_id"])
        self.assertEqual(len(self.record["drawing"]), 15)

    def test_single_stroke_is_never_dropped(self):
        self.record["drawing"] = self.record["drawing"][:1]
        self.assertEqual(make_augmented_view(self.record, drop_fraction=1)["kept_stroke_indices"], [0])

    def test_nontraining_splits_are_rejected(self):
        for split in ["confidence_train", "val_cal", "val_select", "test"]:
            with self.subTest(split=split), self.assertRaises(ValueError):
                make_augmented_view({**self.record, "split": split})

    def test_views_are_reproducible_and_change_across_epochs(self):
        first = make_augmented_view(self.record, epoch=0, drop_fraction=0.35, geometric_augmentation=False)
        self.assertEqual(first, make_augmented_view(self.record, epoch=0, drop_fraction=0.35, geometric_augmentation=False))
        masks = {tuple(make_augmented_view(self.record, epoch=e, drop_fraction=0.35)["kept_stroke_indices"])
                 for e in range(5)}
        self.assertGreater(len(masks), 1)
        kept = first["kept_stroke_indices"]
        self.assertEqual(kept, sorted(set(kept)))
        self.assertEqual(first["drawing"], [self.record["drawing"][i] for i in kept])

    def test_fraction_sets_the_number_removed_in_each_drawing(self):
        for length, removed in [(1,0), (2,1), (3,1), (5,2), (11,4), (43,15)]:
            record = {**self.record, "drawing": [self.record["drawing"][0]] * length}
            view = make_augmented_view(record, geometric_augmentation=False)
            self.assertEqual(len(view["dropped_stroke_indices"]), removed)
            self.assertEqual(view["kept_stroke_indices"][0], 0)

    def test_geometry_is_shared_across_time_and_independent_of_future(self):
        prefix_record = {**self.record, "drawing": self.record["drawing"][:2]}
        prefix = make_augmented_view(prefix_record, drop_fraction=0)
        full = make_augmented_view(self.record, drop_fraction=0)
        self.assertEqual(prefix["transform"], full["transform"])
        self.assertEqual(prefix["drawing"], full["drawing"][:2])
        self.assertEqual(len(self.record["drawing"]), 15)
        transform = full["transform"]
        self.assertLessEqual(abs(transform["rotation_degrees"]), 10)
        self.assertTrue(all(abs(v) <= 0.05 for v in transform["translation_canvas_fraction"]))
        self.assertTrue(0.9 <= transform["scale"] <= 1.1)

    def test_rotation_uses_the_fixed_canvas_center(self):
        result = apply_geometry([[[137.5,127.5],[127.5,137.5]]], {
            "rotation_degrees":90, "translation_canvas_fraction":[0,0], "scale":1})
        self.assertEqual(result, [[[127.5,117.5],[137.5,127.5]]])


class CausalRenderingTests(unittest.TestCase):
    def test_future_strokes_cannot_rescale_an_existing_prefix(self):
        past = [[[100,110],[100,110]]]
        future = [[[0,255],[255,0]]]
        prefix = list(iter_prefix_images(past))[0]
        with_future = list(iter_prefix_images(past + future))[0]
        self.assertIsNone(ImageChops.difference(prefix, with_future).getbbox())

    def test_overlap_and_single_points_preserve_monotone_ink(self):
        stroke = [[20,240],[20,240]]
        images = list(iter_prefix_images([stroke, stroke, [[128],[64]]]))
        self.assertEqual(len(images), 3)
        self.assertEqual(images[0].size, (64,64))
        self.assertIsNone(ImageChops.difference(images[0], images[1]).getbbox())
        for before, after in zip(images, images[1:]):
            self.assertTrue(all(b <= a for b,a in zip(before.tobytes(), after.tobytes())))
        self.assertIsNotNone(list(iter_prefix_images([[[128],[128]]]))[0].getbbox())


if __name__ == "__main__":
    unittest.main()
