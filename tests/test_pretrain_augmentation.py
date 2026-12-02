"""B-stage augmentation must predict the transformed retained trajectory itself."""

from copy import deepcopy
import unittest

import torch

from src.data.dataset import collate_drawings
from src.models import ModelConfig,SketchModel
from src.train.checkpoints import resume_stage_config
from src.train.engine import evaluate,train_epoch
from src.train.losses import future_difference_loss


class PretrainAugmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(2026)
        config=ModelConfig(cnn_channels=(8,16),normalization_groups=4,spatial_grid=2,spatial_channels=4,
                            temporal_dim=32,temporal_layers=1,temporal_heads=4,temporal_feedforward=64,
                            decoder_hidden=32,horizon_embedding_dim=8,dropout=0)
        self.model=SketchModel(config).eval()
        self.items=[]
        for label,(length,indices) in enumerate([(6,[0,3,5]),(3,[0,2])]):
            frames=torch.rand(length,1,64,64)
            # A nonidentity geometric-like pixel change ensures the supervised
            # future cannot accidentally reuse the clean target feature cache.
            augmented=(frames[indices]*0.7).roll(2,dims=-1)
            self.items.append({"frames":frames,"augmented_frames":augmented,"label":label,
                               "key_id":str(label),"split":"model_train",
                               "augmented_loss_mask":torch.ones(len(indices),dtype=torch.bool)})
        self.batch=collate_drawings(self.items)
        self.model.target.freeze_from(self.model.frame_encoder)
        self.model.target.calibrate([self.batch],torch.device("cpu"))
        self.config={"horizons":[1,2,3],"gradient_clip":1000,
                     "pretrain":{"augmentation_prediction_weight":0.5},
                     "finetune":{"prediction_weight":0.1,"augmentation_weight":0.5,
                                  "augmentation_label_smoothing":0.05},
                     "validation_budgets":[1,2,3,5]}

    def run_batch(self,model,batches,config=None):
        optimizer=torch.optim.SGD(model.optimizer_groups("pretrain",0.0),lr=0.0)
        return train_epoch(model,batches,optimizer,"pretrain",config or self.config,torch.device("cpu"))

    def test_augmented_future_targets_use_the_augmented_frames_and_time_grid(self):
        frames=self.batch["augmented_frames"]
        valid=self.batch["augmented_valid_steps"]
        output=self.model(frames,valid,readout_state=False)
        correct=future_difference_loss(output.future_deltas,self.model.target(frames,valid),valid,(1,2,3))
        wrong_targets=self.model.target(self.batch["frames"],self.batch["valid_steps"])[:,:frames.shape[1]]
        wrong=future_difference_loss(output.future_deltas,wrong_targets,valid,(1,2,3))
        self.assertGreater(abs(float(correct.loss.detach()-wrong.loss.detach())),1e-5)
        seen=[]
        hook=self.model.target.register_forward_hook(lambda module,inputs,result:seen.append(inputs[0].detach().clone()))
        target_before=self.model.target.fingerprint()
        result=self.run_batch(self.model,[self.batch])
        hook.remove()
        self.assertEqual(len(seen),2)
        torch.testing.assert_close(seen[1],frames)
        self.assertAlmostEqual(result["augmented_prediction_loss"],float(correct.loss.detach()),places=6)
        self.assertEqual(result["augmented_future_pairs"],correct.valid_pairs)
        self.assertEqual(result["augmented_future_pairs"],4)
        self.assertEqual(target_before,self.model.target.fingerprint())
        self.assertTrue(all(p.grad is None for p in self.model.target.parameters()))

    def test_default_weight_and_disabled_augmentation_have_expected_effect(self):
        first=deepcopy(self.model)
        second=deepcopy(self.model)
        enabled=self.run_batch(first,[self.batch])
        disabled_config=deepcopy(self.config)
        disabled_config["pretrain"]["augmentation_prediction_weight"]=0
        disabled=self.run_batch(second,[self.batch],disabled_config)
        self.assertAlmostEqual(enabled["loss"],disabled["loss"]+0.5*enabled["augmented_prediction_loss"],places=6)
        self.assertEqual(disabled["augmented_future_pairs"],0)
        self.assertGreater(float(next(first.frame_encoder.parameters()).grad.abs().sum()),0)

    def test_single_stroke_augmented_views_skip_only_their_future_objective(self):
        items=deepcopy(self.items)
        for item in items:
            item["augmented_frames"]=item["augmented_frames"][:1]
            item["augmented_loss_mask"]=torch.ones(1,dtype=torch.bool)
        result=self.run_batch(self.model,[collate_drawings(items)])
        self.assertEqual(result["augmented_future_pairs"],0)
        self.assertEqual(result["augmented_prediction_loss"],0)
        self.assertGreater(result["future_pairs"],0)
        self.assertEqual(result["optimizer_steps"],1)

    def test_augmented_b_prediction_does_not_use_class_labels(self):
        other=deepcopy(self.batch)
        other["labels"]=torch.tensor([14,13])
        first=self.run_batch(deepcopy(self.model),[self.batch])
        second=self.run_batch(deepcopy(self.model),[other])
        self.assertEqual(first["loss"],second["loss"])
        self.assertEqual(first["augmented_prediction_loss"],second["augmented_prediction_loss"])

    def test_accumulation_matches_full_batch_when_augmented_lengths_differ(self):
        first=deepcopy(self.model)
        second=deepcopy(self.model)
        first_optimizer=torch.optim.SGD(first.optimizer_groups("pretrain",0.001),lr=0.001)
        second_optimizer=torch.optim.SGD(second.optimizer_groups("pretrain",0.001),lr=0.001)
        config={**self.config,"accumulation_steps":3}
        full=train_epoch(first,[self.batch],first_optimizer,"pretrain",config,torch.device("cpu"))
        partial=train_epoch(second,[collate_drawings([item]) for item in self.items],second_optimizer,
                             "pretrain",config,torch.device("cpu"))
        self.assertAlmostEqual(full["loss"],partial["loss"],places=6)
        for name,value in first.state_dict().items():
            torch.testing.assert_close(value,second.state_dict()[name],atol=2e-6,rtol=1e-5,msg=name)

    def test_validation_uses_only_clean_trajectories_even_when_b_augmentation_is_enabled(self):
        clean={name:value for name,value in self.batch.items() if not name.startswith("augmented_")}
        clean["split"]=["val_select"]*2
        enabled=evaluate(self.model,[clean],"pretrain",self.config,torch.device("cpu"))
        disabled_config=deepcopy(self.config)
        disabled_config["pretrain"]["augmentation_prediction_weight"]=0
        disabled=evaluate(self.model,[clean],"pretrain",disabled_config,torch.device("cpu"))
        self.assertEqual(enabled["loss"],disabled["loss"])

    def test_b_only_recipe_change_does_not_invalidate_warmup_resume(self):
        old={"seed":2026,"horizons":[1],"warmup":{"epochs":20},"pretrain":{"epochs":20}}
        new=deepcopy(old)
        new["pretrain"]["augmentation_prediction_weight"]=0.5
        self.assertEqual(resume_stage_config(old,"warmup"),resume_stage_config(new,"warmup"))
        self.assertNotEqual(resume_stage_config(old,"pretrain"),resume_stage_config(new,"pretrain"))
        new["pretrain"]["augmentation_prediction_weight"]=0
        self.assertEqual(resume_stage_config(old,"pretrain"),resume_stage_config(new,"pretrain"))


if __name__=="__main__":
    unittest.main()
