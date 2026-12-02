"""Guard continuity against collapsed states, padding leakage, and real jumps."""

from copy import deepcopy
import unittest

import torch

from src.models import ModelConfig, SketchModel
from src.models.checkpoint import restore_model_state
from src.train.engine import train_epoch
from src.train.losses import future_difference_loss
from src.train.temporal_losses import temporal_continuity_loss, temporal_options, temporal_regularization


class ContinuityLossTests(unittest.TestCase):
    def test_constant_features_have_zero_continuity_loss(self):
        features = torch.full((2,4,3),0.5,requires_grad=True)
        result = temporal_continuity_loss(features,features.detach(),torch.ones(2,4,dtype=torch.bool))
        for value in [result.alignment,result.velocity,result.smoothness]:
            self.assertEqual(float(value.detach()),0)
        self.assertEqual(result.valid_transitions,6)

    def test_real_large_changes_reduce_smoothing_without_normalizing_gate_away(self):
        state = torch.tensor([[[0.],[2.]]])
        mask = torch.ones(1,2,dtype=torch.bool)
        stationary = temporal_continuity_loss(state,torch.zeros_like(state),mask)
        changing = temporal_continuity_loss(state,torch.tensor([[[0.],[3.]]]),mask)
        self.assertEqual(float(stationary.smoothness),4)
        self.assertLess(float(changing.smoothness),float(stationary.smoothness)*0.001)
        self.assertLess(changing.mean_gate,stationary.mean_gate)

    def test_a_collapsed_state_is_penalized_by_alignment_and_motion_matching(self):
        target = torch.tensor([[[0.],[1.],[2.]]])
        mask = torch.ones(1,3,dtype=torch.bool)
        collapsed = temporal_continuity_loss(torch.zeros_like(target),target,mask)
        correct = temporal_continuity_loss(target,target,mask)
        options = temporal_options({"temporal_regularization": {
            "alignment_weight":0.1,"velocity_weight":0.1,"smoothness_weight":0.01}})
        self.assertGreater(float(collapsed.alignment),0)
        self.assertGreater(float(collapsed.velocity),0)
        self.assertLess(float(temporal_regularization(correct,options)),
                        float(temporal_regularization(collapsed,options)))

    def test_motion_loss_preserves_direction(self):
        target = torch.tensor([[[0.],[1.],[2.]]])
        mask = torch.ones(1,3,dtype=torch.bool)
        correct = temporal_continuity_loss(target,target,mask)
        opposite = temporal_continuity_loss(-target,target,mask)
        self.assertEqual(float(correct.velocity),0)
        self.assertGreater(float(opposite.velocity),0)

    def test_padding_is_ignored_before_arithmetic_and_targets_stay_frozen(self):
        features = torch.tensor([[[0.],[0.8],[float("nan")],[float("nan")]]],requires_grad=True)
        targets = torch.tensor([[[0.],[1.],[float("nan")],[float("nan")]]],requires_grad=True)
        mask = torch.tensor([[True,True,False,False]])
        padded = temporal_continuity_loss(features,targets,mask)
        short = temporal_continuity_loss(features[:,:2],targets[:,:2],mask[:,:2])
        for name in ["alignment","velocity","smoothness"]:
            torch.testing.assert_close(getattr(padded,name),getattr(short,name))
        (padded.alignment+padded.velocity+padded.smoothness).backward()
        self.assertTrue(bool(torch.isfinite(features.grad).all()))
        self.assertEqual(float(features.grad[:,2:].abs().sum()),0)
        self.assertIsNone(targets.grad)

    def test_each_parent_has_equal_alignment_weight(self):
        features = torch.tensor([[[1.],[100.],[100.]],[[2.],[2.],[2.]]])
        mask = torch.tensor([[True,False,False],[True,True,True]])
        result = temporal_continuity_loss(features,torch.zeros_like(features),mask)
        self.assertAlmostEqual(float(result.alignment),1.0,places=6)

    def test_single_stroke_has_alignment_but_no_artificial_transition(self):
        features = torch.ones(2,1,3,requires_grad=True)
        result = temporal_continuity_loss(features,torch.zeros_like(features),torch.ones(2,1,dtype=torch.bool))
        self.assertEqual(result.valid_transitions,0)
        self.assertEqual(float(result.velocity.detach()),0)
        self.assertEqual(float(result.smoothness.detach()),0)
        result.alignment.backward()
        self.assertGreater(float(features.grad.abs().sum()),0)

    def test_temperature_and_weights_are_validated(self):
        with self.assertRaises(ValueError):
            temporal_options({"temporal_regularization":{"velocity_weight":-1}})
        with self.assertRaises(ValueError):
            temporal_continuity_loss(torch.zeros(1,2,1),torch.zeros(1,2,1),
                                      torch.ones(1,2,dtype=torch.bool),evidence_temperature=0)


class TemporalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)
        self.config = ModelConfig(cnn_channels=(8,16),normalization_groups=4,spatial_grid=2,
                                  spatial_channels=4,temporal_dim=32,temporal_layers=2,
                                  temporal_heads=4,temporal_feedforward=64,decoder_hidden=32,
                                  horizon_embedding_dim=8,dropout=0)
        self.model = SketchModel(self.config).eval()
        self.frames = torch.rand(2,5,1,64,64)
        self.valid = torch.ones(2,5,dtype=torch.bool)
        self.batch = {"frames":self.frames,"valid_steps":self.valid,"labels":torch.tensor([0,1]),
                       "split":["model_train"]*2}

    def test_continuity_alone_updates_cnn_transformer_and_readout(self):
        self.model.target.freeze_from(self.model.frame_encoder)
        self.model.target.calibrate([self.batch],torch.device("cpu"))
        output = self.model(self.frames,self.valid)
        targets = self.model.target(self.frames,self.valid)
        terms = temporal_continuity_loss(output.state_features,targets,self.valid)
        (terms.alignment+terms.velocity+0.01*terms.smoothness).backward()
        for module in [self.model.frame_encoder,self.model.temporal,self.model.state_readout]:
            gradients = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
            self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients),0)
        self.assertTrue(all(p.grad is None for p in self.model.target.parameters()))
        ids = {id(p) for group in self.model.optimizer_groups("pretrain",0.001) for p in group["params"]}
        self.assertTrue(all(id(p) in ids for p in self.model.state_readout.parameters()))

    def test_reversing_history_changes_state_while_current_cnn_feature_is_fixed(self):
        original = self.model(self.frames,self.valid)
        reordered = self.frames.clone()
        reordered[:,:-1] = reordered[:,:-1].flip(1)
        changed = self.model(reordered,self.valid)
        torch.testing.assert_close(original.features[:,-1],changed.features[:,-1])
        self.assertGreater(float((original.states[:,-1]-changed.states[:,-1]).abs().max().detach()),1e-5)

    def test_old_backbone_checkpoint_initializes_only_the_new_auxiliary_readout(self):
        original = self.model(self.frames,self.valid,predict_future=False)
        legacy = {name:value for name,value in self.model.state_dict().items()
                  if not name.startswith("state_readout.")}
        restored = SketchModel(self.config).eval()
        self.assertEqual(restore_model_state(restored,legacy),["state_readout"])
        torch.testing.assert_close(original.logits,restored(self.frames,self.valid,predict_future=False).logits)
        self.assertIsNone(restored(self.frames,self.valid,predict_future=False).state_features)
        with self.assertRaises(RuntimeError):
            restore_model_state(restored,{**legacy,"unexpected.weight":torch.ones(1)})

    def test_disabling_regularization_preserves_the_original_predictive_objective(self):
        self.model.target.freeze_from(self.model.frame_encoder)
        self.model.target.calibrate([self.batch],torch.device("cpu"))
        target = self.model.target(self.frames,self.valid)
        expected = future_difference_loss(self.model(self.frames,self.valid).future_deltas,target,self.valid,(1,2,3)).loss
        before = deepcopy(self.model.state_readout.state_dict())
        config = {"horizons":[1,2,3],"gradient_clip":1,"finetune":{"prediction_weight":0.1}}
        optimizer = torch.optim.AdamW(self.model.optimizer_groups("pretrain",0.0001))
        result = train_epoch(self.model,[self.batch],optimizer,"pretrain",config,torch.device("cpu"))
        self.assertAlmostEqual(result["loss"],float(expected.detach()),places=6)
        self.assertEqual(result["temporal_regularization_loss"],0)
        self.assertTrue(all(torch.equal(value,self.model.state_readout.state_dict()[name])
                            for name,value in before.items()))


if __name__ == "__main__":
    unittest.main()
