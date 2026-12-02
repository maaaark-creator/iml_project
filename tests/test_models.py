"""Behavioral contracts for causal CNN/Transformer future-difference learning."""

import math
import unittest

import torch
from torch import nn

from src.data.dataset import SketchPrefixDataset, collate_drawings
from src.models import ModelConfig, SketchModel
from src.train.losses import classification_loss, future_difference_loss
from src.train.engine import seed_everything


class CausalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)
        self.config = ModelConfig(cnn_channels=(8, 16), normalization_groups=4,
                                  spatial_grid=2, spatial_channels=4, temporal_dim=32,
                                  temporal_layers=2, temporal_heads=4, temporal_feedforward=64,
                                  decoder_hidden=32, horizon_embedding_dim=8, dropout=0)
        self.model = SketchModel(self.config).eval()
        self.frames = torch.rand(2, 5, 1, 64, 64)
        self.valid = torch.tensor([[True]*5, [True]*3 + [False]*2])

    def test_output_shapes_and_encoded_blank_initial_difference(self):
        output = self.model(self.frames, self.valid)
        self.assertEqual(output.features.shape, (2,5,16))
        self.assertEqual(output.states.shape, (2,5,32))
        self.assertEqual(output.logits.shape, (2,5,15))
        self.assertEqual(output.future_deltas.shape, (2,5,3,16))
        self.assertEqual(output.state_features.shape, (2,5,16))
        blank = self.model.frame_encoder(torch.zeros(2,1,64,64))
        torch.testing.assert_close(output.observed_delta[:,0], output.features[:,0] - blank)
        self.assertFalse(any(isinstance(module, nn.modules.batchnorm._BatchNorm)
                             for module in self.model.modules()))

    def test_future_replacement_and_prefix_only_are_equivalent_in_train_mode(self):
        self.model.train()  # dropout=0: also checks the training normalization path.
        original = self.model(self.frames, self.valid)
        changed = self.frames.clone()
        changed[:,3:] = torch.randn_like(changed[:,3:]) * 100
        replacement = self.model(changed, self.valid)
        prefix = self.model(self.frames[:,:3], torch.ones(2,3,dtype=torch.bool))
        for name in ["features", "observed_delta", "states", "logits", "future_deltas", "state_features"]:
            expected = getattr(original,name)[:,:3]
            torch.testing.assert_close(expected, getattr(replacement,name)[:,:3], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(expected, getattr(prefix,name), atol=1e-6, rtol=1e-5)

    def test_padding_and_other_drawings_cannot_change_a_prefix(self):
        original = self.model(self.frames, self.valid)
        padded = torch.full((2,9,1,64,64), float("nan"))
        padded[:,:5] = self.frames
        valid = torch.cat([self.valid, torch.zeros(2,4,dtype=torch.bool)],dim=1)
        output = self.model(padded, valid)
        torch.testing.assert_close(output.logits[:,:5], original.logits, atol=1e-6, rtol=1e-5)
        self.assertTrue(bool(torch.isfinite(output.logits).all()))
        changed = self.frames.clone()
        changed[0] *= 1000
        other = self.model(changed,self.valid)
        torch.testing.assert_close(original.logits[1,:3],other.logits[1,:3],atol=1e-6,rtol=1e-5)

    def test_long_drawings_are_not_truncated(self):
        output = self.model(torch.rand(1,47,1,64,64))
        self.assertEqual(output.logits.shape, (1,47,15))

    def test_invalid_noncontiguous_padding_is_rejected(self):
        valid = self.valid.clone()
        valid[0,1] = False
        with self.assertRaises(ValueError):
            self.model(self.frames,valid)

    def test_predictive_gradient_updates_both_backbones_but_not_target(self):
        self.model.target.freeze_from(self.model.frame_encoder)
        batches = [{"frames":self.frames,"valid_steps":self.valid,"split":["model_train"]*2}]
        self.model.target.calibrate(batches,torch.device("cpu"))
        before_target = self.model.target.fingerprint()
        before_online = next(self.model.frame_encoder.parameters()).detach().clone()
        self.model.train()
        self.assertFalse(self.model.target.training)
        output = self.model(self.frames,self.valid)
        target = self.model.target(self.frames,self.valid)
        result = future_difference_loss(output.future_deltas,target,self.valid,(1,2,3))
        self.assertEqual(result.valid_pairs, 12)
        result.loss.backward()
        for module in [self.model.frame_encoder,self.model.temporal,self.model.future_decoder]:
            gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
            self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients),0)
        self.assertTrue(all(parameter.grad is None and not parameter.requires_grad
                            for parameter in self.model.target.parameters()))
        optimizer = torch.optim.AdamW(self.model.optimizer_groups("pretrain", 0.001))
        optimizer.step()
        self.assertFalse(torch.equal(before_online,next(self.model.frame_encoder.parameters())))
        self.assertEqual(before_target,self.model.target.fingerprint())

    def test_target_requires_calibration_and_rejects_validation_statistics(self):
        with self.assertRaises(RuntimeError):
            self.model.target(self.frames,self.valid)
        with self.assertRaises(ValueError):
            self.model.target.calibrate([{"frames":self.frames,"valid_steps":self.valid,
                                          "split":["val_select"]*2}],torch.device("cpu"))


class ObjectiveTests(unittest.TestCase):
    def test_classification_averages_parents_before_averaging_batch(self):
        logits = torch.log(torch.tensor([[[0.9,0.1]]*3, [[0.2,0.8]]*3]))
        valid = torch.tensor([[True,False,False], [True,True,True]])
        loss = classification_loss(logits,torch.tensor([0,0]),valid)
        self.assertAlmostEqual(float(loss),(-math.log(0.9)-math.log(0.2))/2,places=6)

    def test_multistep_targets_are_relative_to_current_state(self):
        target = torch.tensor([[[0.],[1.],[3.],[6.]]],requires_grad=True)
        prediction = torch.zeros(1,4,3,1)
        prediction[0,:3,0,0] = torch.tensor([1.,2.,3.])
        prediction[0,:2,1,0] = torch.tensor([3.,5.])
        prediction[0,0,2,0] = 6
        prediction.requires_grad_()
        result = future_difference_loss(prediction,target,torch.ones(1,4,dtype=torch.bool),(1,2,3))
        self.assertEqual(result.valid_pairs,6)
        self.assertEqual(float(result.loss.detach()),0)
        result.loss.backward()
        self.assertIsNone(target.grad)

    def test_single_stroke_has_no_future_loss_but_keeps_classification(self):
        prediction = torch.randn(2,1,3,16,requires_grad=True)
        valid = torch.ones(2,1,dtype=torch.bool)
        future = future_difference_loss(prediction,torch.randn(2,1,16),valid,(1,2,3))
        self.assertEqual(future.valid_pairs,0)
        self.assertEqual(float(future.loss.detach()),0)
        future.loss.backward()
        self.assertTrue(bool(torch.isfinite(prediction.grad).all()))
        logits = torch.randn(2,1,15,requires_grad=True)
        classification_loss(logits,torch.tensor([0,1]),valid).backward()
        self.assertGreater(float(logits.grad.abs().sum()),0)


class DatasetConnectionTests(unittest.TestCase):
    def test_existing_manifests_and_epoch_augmentation_feed_the_model(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        data = SketchPrefixDataset(root,"model_train",augment=True,limit_per_class=1)
        self.assertEqual(len(data),15)
        items = [data[index] for index in [0,1,2]]
        batch = collate_drawings(items)
        self.assertEqual(batch["frames"].shape[2:],(1,64,64))
        self.assertEqual(batch["valid_steps"].sum(1).tolist(),[data.records[i]["num_strokes"] for i in [0,1,2]])
        for item in items:
            expected = len(item["frames"]) - min(len(item["frames"])-1,math.floor(len(item["frames"])*0.35+0.5))
            self.assertEqual(len(item["augmented_frames"]),expected)
        data.set_epoch(1)
        self.assertEqual(data[0]["key_id"],items[0]["key_id"])
        self.assertFalse(torch.equal(data[0]["augmented_frames"],items[0]["augmented_frames"]))
        with self.assertRaises(ValueError):
            SketchPrefixDataset(root,"test",augment=True,limit_per_class=1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class CudaPrecisionTests(unittest.TestCase):
    def test_prefix_recompute_preserves_fp32_features_with_different_frame_batch_sizes(self):
        # Reproduce the RTX 3060 cuDNN default before initializing the training run.
        torch.backends.cudnn.allow_tf32 = True
        seed_everything(2026)
        model = SketchModel(ModelConfig(dropout=0)).cuda().eval()
        frames = torch.rand(4,9,1,64,64,device="cuda")
        with torch.no_grad():
            full = model(frames)
            prefix = model(frames[:,:2])
        torch.testing.assert_close(full.features[:,:2],prefix.features,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(full.logits[:,:2],prefix.logits,atol=1e-6,rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
