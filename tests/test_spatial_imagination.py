"""Causal inputs, spatial futures, coherent mixture likelihood and fair training."""

from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
import unittest

import torch

from src.data.render import RenderConfig
from src.data.spatial_future_dataset import (SpatialFutureDataset, collate_spatial_futures,
                                             prefix_future_examples, resample_stroke)
from src.models import ModelConfig, SketchModel
from src.models.spatial_imagination import (ImaginationConfig, SpatialFutureDecoder,
                                            SpatialImaginationModel, SpatialPrediction, rasterize_trajectories)
from src.train.imagination_engine import train_imagination_epoch
from src.train.imagination_losses import imagination_objective, spatial_future_loss


def tiny_configs():
    encoder = ModelConfig(cnn_channels=(8, 16), normalization_groups=4, spatial_channels=4, spatial_grid=2)
    imagination = ImaginationConfig(num_candidates=3, future_strokes=2, points_per_stroke=4,
        context_dim=24, mode_dim=8, decoder_dim=32, candidate_dim=16, raster_size=16)
    return encoder, imagination


def sample_items():
    result = []
    for index, drawing in enumerate([
        [[[10], [20]]],
        [[[10, 50], [10, 50]], [[100, 140], [30, 80]]],
        [[[0, 255], [40, 40]], [[20, 80], [40, 130]], [[200, 220], [120, 250]]],
    ]):
        item = prefix_future_examples(drawing, RenderConfig(), budgets=(1, 2), weights=(0.8, 0.2),
                                      future_strokes=2, points_per_stroke=4)
        item.update(label=index, key_id=str(index), split="model_train")
        result.append(item)
    return result


class FutureDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_resampling_preserves_absolute_endpoints_and_degenerate_dot(self):
        line = resample_stroke([[0, 0, 255], [0, 0, 255]], 5)
        torch.testing.assert_close(line[0], torch.tensor([-1., -1.]))
        torch.testing.assert_close(line[-1], torch.tensor([1., 1.]))
        torch.testing.assert_close(line[2], torch.zeros(2), atol=1e-6, rtol=0)
        dot = resample_stroke([[255], [0]], 4)
        torch.testing.assert_close(dot, torch.tensor([[1., -1.]]).expand(4, -1))

    def test_future_replacement_changes_targets_but_cannot_change_first_input(self):
        original = [[[20, 100], [30, 110]], [[110, 150], [120, 200]]]
        replaced = [original[0], [[250, 255], [0, 2]], [[0, 0], [0, 255]]]
        first = prefix_future_examples(original, RenderConfig(), budgets=(1,), weights=(1,), points_per_stroke=4)
        second = prefix_future_examples(replaced, RenderConfig(), budgets=(1,), weights=(1,), points_per_stroke=4)
        self.assertTrue(torch.equal(first["images"], second["images"]))
        self.assertTrue(torch.equal(first["observed_steps"], second["observed_steps"]))
        self.assertFalse(torch.equal(first["future_points"], second["future_points"]))

    def test_single_stroke_examples_keep_classification_and_supervise_no_future(self):
        item = sample_items()[0]
        self.assertEqual(item["images"].shape, (2, 1, 64, 64))
        self.assertFalse(bool(item["future_valid"].any()))
        torch.testing.assert_close(item["prefix_weights"], torch.tensor([0.8, 0.2]))
        self.assertEqual(item["observed_steps"].tolist(), [1, 1])

    def test_real_augmented_targets_are_derived_from_the_transformed_trajectory(self):
        from src.data.augment import make_augmented_view
        root = Path(__file__).resolve().parents[1]
        data = SpatialFutureDataset(root, "model_train", budgets=(1, 2), weights=(0.8, 0.2),
            points_per_stroke=4, augmentation_weight=0.5, limit_per_class=1)
        index = next(i for i, row in enumerate(data.records) if len(row["drawing"]) >= 3)
        item = data[index]
        view = make_augmented_view(data.records[index], seed=data.seed, epoch=data.epoch,
            drop_fraction=data.drop_fraction, geometric_augmentation=data.geometry)
        expected = prefix_future_examples(view["drawing"], data.render_config, budgets=(1, 2),
            weights=(0.8, 0.2), future_strokes=3, points_per_stroke=4)
        torch.testing.assert_close(item["future_points"][2:], expected["future_points"])
        torch.testing.assert_close(item["images"][2:], expected["images"])
        self.assertAlmostEqual(float(item["prefix_weights"].sum()), 1.0, places=6)
        with self.assertRaises(ValueError):
            SpatialFutureDataset(root, "val_select", augmentation_weight=0.5, limit_per_class=1)


class SpatialPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(27)
        self.encoder_config, self.config = tiny_configs()

    def test_all_variants_initially_reproduce_the_same_image_classifier(self):
        original = SketchModel(self.encoder_config).eval()
        checkpoint = {"stage": "warmup", "stage_complete": True, "model_state": original.state_dict()}
        images = torch.rand(2, 1, 64, 64)
        with torch.no_grad():
            expected = original.image_logits(images[:, None], torch.ones(2, 1, dtype=torch.bool))[:, 0]
            for variant in ("baseline", "auxiliary", "imagination"):
                model = SpatialImaginationModel(self.encoder_config, self.config, variant=variant).eval()
                model.initialize_from_warmup(checkpoint)
                torch.testing.assert_close(model(images).logits, expected, atol=1e-6, rtol=1e-5)

    def test_predictions_only_depend_on_current_input_and_have_coherent_shapes(self):
        model = SpatialImaginationModel(self.encoder_config, self.config).eval()
        image = torch.rand(1, 1, 64, 64)
        with torch.no_grad():
            original = model(image, return_images=True)
            together = model(torch.cat((image, torch.rand_like(image) * 100)), return_images=True)
        torch.testing.assert_close(original.prediction.means, together.prediction.means[:1], atol=1e-6, rtol=1e-5)
        self.assertEqual(original.prediction.means.shape, (1, 3, 2, 4, 2))
        self.assertEqual(original.candidate_images.shape, (1, 3, 3, 16, 16))
        self.assertTrue(bool(torch.isfinite(original.candidate_images).all()))
        self.assertGreater(float((original.prediction.means[:, 0] - original.prediction.means[:, 1]).abs().max()), 1e-5)
        torch.testing.assert_close(original.candidate_weights.sum(1), torch.ones(1))

    def test_polyline_renderer_preserves_left_right_positions_and_single_point_strokes(self):
        left = torch.tensor([[[[[-0.6, -0.7], [-0.6, 0.7]]]]])
        right = left.clone()
        right[..., 0] *= -1
        first = rasterize_trajectories(left, size=32)[0, 0, 0]
        second = rasterize_trajectories(right, size=32)[0, 0, 0]
        self.assertLess(int(first.sum(0).argmax()), 12)
        self.assertGreater(int(second.sum(0).argmax()), 20)
        dot = rasterize_trajectories(torch.zeros(1, 1, 1, 2, 2), size=16)
        self.assertTrue(bool(torch.isfinite(dot).all()))
        self.assertGreater(float(dot.max()), 0.01)

    def test_classification_really_uses_imagined_geometry_without_supervising_it_from_labels(self):
        model = SpatialImaginationModel(self.encoder_config, self.config).eval()
        torch.nn.init.normal_(model.correction.weight, std=0.2)
        image = torch.zeros(1, 1, 64, 64)
        logits = []
        for position in (-0.7, 0.7):
            def change_future(module, inputs, output):
                points = torch.full_like(output.means, position)
                return replace(output, means=points)
            hook = model.future_decoder.register_forward_hook(change_future)
            logits.append(model(image).logits)
            hook.remove()
        self.assertGreater(float((logits[0] - logits[1]).abs().max().detach()), 1e-6)
        model.zero_grad(set_to_none=True)
        model(image).logits.square().sum().backward()
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.candidate_encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.future_decoder.parameters()))

    def test_joint_future_density_cannot_pick_a_different_mode_for_each_horizon(self):
        means = torch.zeros(1, 2, 2, 2, 2)
        means[:, 0, 1] = 1
        means[:, 1, 0] = 1
        prediction = SpatialPrediction(means, torch.full((1, 2, 2), math.log(0.1)),
            torch.zeros(1, 2), torch.zeros(1, 2, 3))
        target, valid = torch.zeros(1, 2, 2, 2), torch.ones(1, 2, dtype=torch.bool)
        mismatched = spatial_future_loss(prediction, target, valid).nll_per_observation
        correct = spatial_future_loss(replace(prediction, means=torch.zeros_like(means)), target, valid).nll_per_observation
        self.assertGreater(float(mismatched - correct), 10)

    def test_masked_nan_targets_and_no_future_do_not_corrupt_loss_or_gradients(self):
        means = torch.randn(2, 3, 2, 4, 2, requires_grad=True)
        counts = torch.zeros(2, 3, 3, requires_grad=True)
        prediction = SpatialPrediction(means, torch.zeros(2, 3, 2), torch.zeros(2, 3), counts)
        target = torch.full((2, 2, 4, 2), float("nan"))
        valid = torch.zeros(2, 2, dtype=torch.bool)
        loss = spatial_future_loss(prediction, target, valid)
        torch.testing.assert_close(loss.nll_per_observation, torch.full((2,), math.log(3)))
        loss.nll_per_observation.mean().backward()
        self.assertTrue(bool(torch.isfinite(means.grad).all()))
        self.assertEqual(float(means.grad.abs().sum()), 0)
        self.assertGreater(float(counts.grad.abs().sum()), 0)

    def test_density_normalization_matches_a_single_gaussian_and_count_probability(self):
        means = torch.full((1, 1, 2, 4, 2), 0.1)
        prediction = SpatialPrediction(means, torch.full((1, 1, 2), math.log(0.2)),
            torch.zeros(1, 1), torch.zeros(1, 1, 3))
        result = spatial_future_loss(prediction, torch.zeros(1, 2, 4, 2), torch.tensor([[True, False]]))
        expected = 0.5 * ((0.1 / 0.2)**2 + 2 * math.log(0.2) + math.log(2 * math.pi)) + math.log(3) / 8
        self.assertAlmostEqual(float(result.nll_per_observation), expected, places=5)

    def test_decoder_can_learn_known_spatial_futures_without_class_labels(self):
        decoder = SpatialFutureDecoder(self.encoder_config.feature_dim, self.config)
        features = torch.randn(4, self.encoder_config.feature_dim)
        target = torch.rand(4, 2, 4, 2) - 0.5
        valid = torch.ones(4, 2, dtype=torch.bool)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=0.01)
        initial_result = spatial_future_loss(decoder(features, torch.ones(4)), target, valid)
        initial = float(initial_result.nll_per_observation.mean().detach())
        initial_mse = float(initial_result.best_mode_mse_per_observation.mean().detach())
        for _ in range(35):
            optimizer.zero_grad(set_to_none=True)
            loss = spatial_future_loss(decoder(features, torch.ones(4)), target, valid).nll_per_observation.mean()
            loss.backward()
            optimizer.step()
        final_result = spatial_future_loss(decoder(features, torch.ones(4)), target, valid)
        final = float(final_result.nll_per_observation.mean().detach())
        self.assertLess(final, initial - 0.5)
        self.assertLess(float(final_result.best_mode_mse_per_observation.mean().detach()), initial_mse * 0.5)


class ImaginationTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_accumulation_keeps_whole_parent_weights_and_handles_eos_only_parents(self):
        torch.manual_seed(19)
        encoder, config = tiny_configs()
        first = SpatialImaginationModel(encoder, config)
        second = deepcopy(first)
        items = sample_items()
        options = {"accumulation_steps": 1, "prediction_weight": 0.2, "count_weight": 0.1,
                   "gradient_clip": 1000, "log_every_steps": 0}
        large = train_imagination_epoch(first, [collate_spatial_futures(items)],
            torch.optim.SGD(first.parameters(), lr=0.001), options, torch.device("cpu"))
        small = train_imagination_epoch(second, [collate_spatial_futures([item]) for item in items],
            torch.optim.SGD(second.parameters(), lr=0.001), {**options, "accumulation_steps": 8}, torch.device("cpu"))
        self.assertEqual(small["optimizer_steps"], 1)
        self.assertAlmostEqual(large["loss"], small["loss"], places=5)
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], atol=2e-6, rtol=2e-5, msg=name)

    def test_only_first_classification_weight_can_contribute_when_requested(self):
        encoder, config = tiny_configs()
        model = SpatialImaginationModel(encoder, config, variant="baseline")
        batch = collate_spatial_futures(sample_items())
        batch["prefix_weights"][:] = torch.tensor([1., 0.])
        output = model(batch["images"].flatten(0, 1), batch["observed_steps"].flatten())
        loss = imagination_objective(output, batch, {"prediction_weight": 0, "count_weight": 0})["loss"]
        expected = torch.nn.functional.cross_entropy(output.logits.reshape(3, 2, 15)[:, 0], batch["labels"], reduction="none")
        torch.testing.assert_close(loss, expected)

    def test_validation_drawings_are_rejected_before_any_optimizer_step(self):
        encoder, config = tiny_configs()
        model = SpatialImaginationModel(encoder, config)
        batch = collate_spatial_futures(sample_items())
        batch["split"][0] = "val_select"
        with self.assertRaises(ValueError):
            train_imagination_epoch(model, [batch], torch.optim.SGD(model.parameters(), lr=0.001),
                {"accumulation_steps": 8, "gradient_clip": 1}, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
