"""Verify pretrained adaptation, accumulation, and epoch recovery essentials."""

from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from src.data.dataset import SketchPrefixDataset, collate_drawings
from src.models import ModelConfig, SketchModel
from src.models.frame_encoder import ConvNeXtFrameEncoder
from src.train.checkpoints import atomic_torch_save, capture_rng, restore_rng
from src.train.engine import evaluate, seed_everything, train_epoch


class ConvNeXtEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        seed_everything(2026)
        cls.config = ModelConfig(encoder_type="convnext_tiny",image_size=128,encoder_frame_chunk_size=2)
        cls.encoder = ConvNeXtFrameEncoder(cls.config).eval()

    def test_backbone_weights_are_exactly_the_official_pretrained_values(self):
        path = Path(torch.hub.get_dir())/"checkpoints/convnext_tiny-983f1562.pth"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d")
        official = torch.load(path,map_location="cpu",weights_only=True)
        for name,value in self.encoder.backbone.state_dict().items():
            self.assertTrue(torch.equal(value,official["features."+name]),name)

    def test_white_paper_rgb_normalization_preserves_original_grayscale_input(self):
        images = torch.zeros(1,1,128,128)
        images[:,:,10,10] = 1
        normalized = self.encoder.normalize_images(images)
        self.assertEqual(normalized.shape,(1,3,128,128))
        torch.testing.assert_close(normalized[0,:,0,0],(1-self.encoder.input_mean.flatten())/self.encoder.input_std.flatten())
        torch.testing.assert_close(normalized[0,:,10,10],-self.encoder.input_mean.flatten()/self.encoder.input_std.flatten())
        self.assertEqual(float(images.sum()),1)

    def test_checkpointed_encoder_matches_ordinary_forward_and_backward(self):
        images = torch.rand(3,1,128,128)
        self.encoder.train()
        original_config = self.encoder.config
        gradients = []
        outputs = []
        for enabled in [False,True]:
            self.encoder.config = replace(original_config,encoder_gradient_checkpointing=enabled)
            self.encoder.zero_grad(set_to_none=True)
            output = self.encoder(images)
            output.square().mean().backward()
            outputs.append(output.detach())
            gradients.append(next(self.encoder.backbone.parameters()).grad.detach().clone())
        torch.testing.assert_close(outputs[0],outputs[1],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(gradients[0],gradients[1],atol=1e-6,rtol=1e-5)
        self.encoder.zero_grad(set_to_none=True)
        self.encoder.config = original_config
        self.encoder.eval()

    def test_no_batch_norm_and_expected_512_dimensional_spatial_readout(self):
        with torch.no_grad():
            output = self.encoder(torch.zeros(1,1,128,128))
        self.assertEqual(output.shape,(1,512))
        self.assertFalse(any(isinstance(module,torch.nn.modules.batchnorm._BatchNorm)
                             for module in self.encoder.modules()))

    def test_vector_rendering_can_use_the_convnext_resolution_directly(self):
        data = SketchPrefixDataset(Path(__file__).resolve().parents[1],"model_train",limit_per_class=1,image_size=128)
        item = data[0]
        self.assertEqual(item["frames"].shape[1:],(1,128,128))
        self.assertEqual(len(item["frames"]),data.records[0]["num_strokes"])
        self.assertEqual(data.render_config.margin,4)
        self.assertEqual(data.render_config.line_width,3)


class AccumulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def _compare(self, stage):
        seed_everything(2026)
        config = ModelConfig(cnn_channels=(8,16),normalization_groups=4,spatial_grid=2,spatial_channels=4,
                              temporal_dim=32,temporal_layers=1,temporal_heads=4,temporal_feedforward=64,
                              decoder_hidden=32,horizon_embedding_dim=8,dropout=0)
        items = []
        for label,length in enumerate([1,2,5]):
            frames = torch.rand(length,1,64,64)
            item = {"frames":frames,"label":label,"key_id":str(label),"split":"model_train",
                    "augmented_frames":frames.clone(),"augmented_loss_mask":torch.ones(length,dtype=torch.bool)}
            if label==0:
                item["augmented_loss_mask"].zero_()
            items.append(item)
        combined = collate_drawings(items)
        first = SketchModel(config)
        first.target.freeze_from(first.frame_encoder)
        first.target.calibrate([combined],torch.device("cpu"))
        second = deepcopy(first)
        training = {"horizons":[1,2,3],"gradient_clip":1000,
                    "temporal_regularization":{"alignment_weight":0.1,"velocity_weight":0.1,"smoothness_weight":0.01},
                    "finetune":{"prediction_weight":0.1,"augmentation_weight":0.5,"augmentation_label_smoothing":0.05}}
        optimizer1 = torch.optim.SGD(first.optimizer_groups(stage,0.001),lr=0.001)
        optimizer2 = torch.optim.SGD(second.optimizer_groups(stage,0.001),lr=0.001)
        large = train_epoch(first,[combined],optimizer1,stage,{**training,"accumulation_steps":1},torch.device("cpu"))
        accumulated = train_epoch(second,[collate_drawings([item]) for item in items],optimizer2,stage,
                                    {**training,"accumulation_steps":4},torch.device("cpu"))
        self.assertEqual(accumulated["optimizer_steps"],1)
        self.assertAlmostEqual(large["loss"],accumulated["loss"],places=5)
        for name,value in first.state_dict().items():
            torch.testing.assert_close(value,second.state_dict()[name],atol=2e-6,rtol=1e-5,msg=name)
        if stage=="pretrain":
            validation_config={**training,"validation_budgets":[1,2,3,5]}
            full=evaluate(first,[combined],stage,validation_config,torch.device("cpu"))
            separate=evaluate(first,[collate_drawings([item]) for item in items],stage,validation_config,torch.device("cpu"))
            self.assertAlmostEqual(full["loss"],separate["loss"],places=5)

    def test_warmup_accumulation_matches_full_batch_including_partial_window(self):
        self._compare("warmup")

    def test_predictive_and_continuity_losses_keep_their_own_parent_denominators(self):
        self._compare("pretrain")

    def test_finetune_handles_missing_augmented_supervision_without_reweighting_parents(self):
        self._compare("finetune")

    def test_validation_parents_cannot_enter_a_training_update(self):
        config=ModelConfig(cnn_channels=(8,16),normalization_groups=4)
        model=SketchModel(config)
        batch={"frames":torch.zeros(1,1,1,64,64),"valid_steps":torch.ones(1,1,dtype=torch.bool),
               "labels":torch.tensor([0]),"split":["val_select"]}
        training={"horizons":[1],"gradient_clip":1}
        optimizer=torch.optim.SGD(model.parameters(),lr=0.001)
        with self.assertRaises(ValueError):
            train_epoch(model,[batch],optimizer,"warmup",training,torch.device("cpu"))


class RecoveryTests(unittest.TestCase):
    def test_rng_snapshot_roundtrips_through_safe_atomic_checkpoint(self):
        seed_everything(17)
        generator=torch.Generator().manual_seed(19)
        snapshot=capture_rng(generator)
        expected=(random.random(),np.random.rand(),torch.rand(3),torch.rand(3,generator=generator))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"last.pt"
            atomic_torch_save({"rng_state":snapshot},path)
            restored=torch.load(path,weights_only=True,map_location="cpu")
            restore_rng(restored["rng_state"],generator)
            self.assertFalse(path.with_suffix(".pt.tmp").exists())
        self.assertEqual(random.random(),expected[0])
        self.assertEqual(np.random.rand(),expected[1])
        torch.testing.assert_close(torch.rand(3),expected[2],atol=0,rtol=0)
        torch.testing.assert_close(torch.rand(3,generator=generator),expected[3],atol=0,rtol=0)


if __name__ == "__main__":
    unittest.main()
