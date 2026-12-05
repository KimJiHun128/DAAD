
# DAAD: CTCA anomaly detection experiments built on the SimpleNet codebase.
# Original SimpleNet source: https://github.com/DonaldRR/SimpleNet
# See LICENSE and third_party/patchcore for license and attribution details.
# The script is based on the code of PatchCore (https://github.com/amazon-science/patchcore-inspection)


"""detection methods."""
import logging
import os
import shutil
import subprocess
import sys
from collections import OrderedDict
import matplotlib.pyplot as plt
import pandas as pd
import math
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.tensorboard import SummaryWriter
import time
import common
import metrics
from utils import plot_segmentation_images
import pickle
import itertools
import gc
import matplotlib.cm as cm
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D


LOGGER = logging.getLogger(__name__)


def init_weight(m):

    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
    elif isinstance(m, torch.nn.Conv2d):
        torch.nn.init.xavier_normal_(m.weight)


class Discriminator(torch.nn.Module):
    def __init__(self, in_planes, n_layers=1, hidden=None):
        super(Discriminator, self).__init__()

        _hidden = in_planes if hidden is None else hidden
        self.body = torch.nn.Sequential()
        for i in range(n_layers-1):
            _in = in_planes if i == 0 else _hidden
            _hidden = int(_hidden // 1.5) if hidden is None else hidden
            self.body.add_module('block%d'%(i+1),
                                 torch.nn.Sequential(
                                     torch.nn.Linear(_in, _hidden),
                                     torch.nn.BatchNorm1d(_hidden),
                                     torch.nn.LeakyReLU(0.2)
                                 ))
        self.tail = torch.nn.Linear(_hidden, 1, bias=False)
        self.apply(init_weight)

    def forward(self,x):
        x = self.body(x)
        x = self.tail(x)
        return x


class Projection(torch.nn.Module):
    
    def __init__(self, in_planes, out_planes=None, n_layers=1, layer_type=0):
        super(Projection, self).__init__()
        
        if out_planes is None:
            out_planes = in_planes
        self.layers = torch.nn.Sequential()
        _in = None
        _out = None
        for i in range(n_layers):
            _in = in_planes if i == 0 else _out
            _out = out_planes 
            self.layers.add_module(f"{i}fc", 
                                   torch.nn.Linear(_in, _out))
            if i < n_layers - 1:


                if layer_type > 1:
                    self.layers.add_module(f"{i}relu",
                                           torch.nn.LeakyReLU(.2))
        self.apply(init_weight)
    
    def forward(self, x):
        
        x = self.layers(x)
        return x


class TBWrapper:
    
    def __init__(self, log_dir):
        self.g_iter = 0
        self.logger = SummaryWriter(log_dir=log_dir)
    
    def step(self):
        self.g_iter += 1

class SimpleNet(torch.nn.Module):
    def __init__(self, device):
        """anomaly detection class."""
        super(SimpleNet, self).__init__()
        self.device = device
        self.use_data_parallel = True
    def load(
        self,
        backbone,
        layers_to_extract_from,
        device,
        input_shape,
        pretrain_embed_dimension, # 1536
        target_embed_dimension, # 1536
        patchsize=3, # 3
        patchstride=6,
        embedding_size=None, # 256
        meta_epochs=1, # 40
        aed_meta_epochs=1,
        gan_epochs=1, # 4
        noise_std=0.05,
        mix_noise=1,
        noise_type="GAU",
        dsc_layers=2, # 2
        dsc_hidden=None, # 1024
        dsc_margin=.8, # .5
        dsc_lr=0.0002,
        train_backbone=False,
        auto_noise=0,
        cos_lr=False,
        lr=1e-3,
        pre_proj=0, # 1
        proj_layer_type=0,
        true_FLA = 1,
        false_FLA=1,
        fs_keep_ratio = 0.5,
        fs_mode = "both",
        image_gap = 5,
        **kwargs,
    ):
        self.true_FLA = true_FLA
        self.false_FLA = false_FLA
        self.fs_keep_ratio = fs_keep_ratio
        self.fs_mode = fs_mode
        self.image_gap = image_gap


        self.backbone = backbone.to(device)
        self.layers_to_extract_from = layers_to_extract_from
        self.input_shape = input_shape

        self.device = device
        self.patch_maker = PatchMaker(patchsize, stride=patchstride)

        self.forward_modules = torch.nn.ModuleDict({})


        feature_aggregator = common.NetworkFeatureAggregator(
            self.backbone, self.layers_to_extract_from, self.device, train_backbone
        )
        feature_dimensions = feature_aggregator.feature_dimensions(input_shape)
        self.forward_modules["feature_aggregator"] = feature_aggregator

        preprocessing = common.Preprocessing(
            feature_dimensions, pretrain_embed_dimension
        )
        self.forward_modules["preprocessing"] = preprocessing

        self.target_embed_dimension = target_embed_dimension
        preadapt_aggregator = common.Aggregator(
            target_dim=target_embed_dimension
        )

        _ = preadapt_aggregator.to(self.device)

        self.forward_modules["preadapt_aggregator"] = preadapt_aggregator

        self.anomaly_segmentor = common.RescaleSegmentor(
            device=self.device, target_size=input_shape[-2:]
        )

        self.embedding_size = embedding_size if embedding_size is not None else self.target_embed_dimension
        self.meta_epochs = meta_epochs
        self.lr = lr
        self.cos_lr = cos_lr
        self.train_backbone = train_backbone
        if self.train_backbone:
            self.backbone_opt = torch.optim.AdamW(self.forward_modules["feature_aggregator"].backbone.parameters(), lr)
        # AED
        self.aed_meta_epochs = aed_meta_epochs

        self.pre_proj = pre_proj

        if self.pre_proj > 0:


            self.pre_projection = Projection(self.target_embed_dimension, self.target_embed_dimension, pre_proj, proj_layer_type)
            self.pre_projection.to(self.device)
            self.proj_opt = torch.optim.AdamW(self.pre_projection.parameters(), lr*.1)

        # Discriminator
        self.auto_noise = [auto_noise, None]
        self.dsc_lr = dsc_lr
        self.gan_epochs = gan_epochs
        self.mix_noise = mix_noise
        self.noise_type = noise_type
        self.noise_std = noise_std
        self.discriminator = Discriminator(self.target_embed_dimension, n_layers=dsc_layers, hidden=dsc_hidden)
        self.discriminator.to(self.device)
        self.dsc_opt = torch.optim.Adam(self.discriminator.parameters(), lr=self.dsc_lr, weight_decay=1e-5)
        self.dsc_schl = torch.optim.lr_scheduler.CosineAnnealingLR(self.dsc_opt, (meta_epochs - aed_meta_epochs) * gan_epochs, self.dsc_lr*.4)
        self.dsc_margin= dsc_margin 

        self.model_dir = ""
        self.dataset_name = ""
        self.tau = 1
        self.logger = None

    def set_model_dir(self, model_dir, dataset_name):

        self.model_dir = model_dir 
        os.makedirs(self.model_dir, exist_ok=True)
        self.ckpt_dir = os.path.join(self.model_dir, dataset_name)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.tb_dir = os.path.join(self.ckpt_dir, "tb")
        os.makedirs(self.tb_dir, exist_ok=True)
        self.logger = TBWrapper(self.tb_dir) #SummaryWriter(log_dir=tb_dir)

    def apply_feature_augmentation(self, feats, case, patch_gap, image_gap, lambda_value=0.5):
        """Augment patch features using the selected FLA mode.

        Pair rows at an offset of patch_gap * image_gap, where patch_gap
        is the number of patches per image. Modes 2 and 3 append
        interpolation or extrapolation to the original features. Mode 5
        returns the two synthetic sets, and mode 6 builds them from noisy
        features. Mode 0 bypasses augmentation and mode 1 adds noise.
        """


        if case == 0:
            final_feats = feats


        elif case == 1:
            with torch.no_grad():
                noise_idxs = torch.randint(0, self.mix_noise, (feats.shape[0],), device=self.device)  # (N,)
                noise_one_hot = torch.nn.functional.one_hot(noise_idxs, num_classes=self.mix_noise).to(
                    self.device)  # (N, K)
                noise_list = [
                    torch.normal(mean=0, std=self.noise_std * (1.1 ** k), size=feats.shape, device=self.device)
                    for k in range(self.mix_noise)
                ]
                noise = torch.stack(noise_list, dim=1)  # (N, K, C)
                noise = (noise * noise_one_hot.unsqueeze(-1)).sum(1)  # (N, C)


            final_feats = feats + noise
            del noise_idxs, noise_one_hot, noise


        elif case == 2:
            interpolated_feats = torch.empty_like(feats)
            for i in range(feats.shape[0] - patch_gap * image_gap):
                if i + patch_gap * image_gap < feats.shape[0]:
                    feat1 = feats[i]
                    feat2 = feats[i + patch_gap * image_gap]
                    interpolated_feat = (1 - lambda_value) * feat1 + lambda_value * feat2
                    interpolated_feats[i] = interpolated_feat


            updated_interpolated_feats = interpolated_feats[:feats.shape[0] - patch_gap * image_gap]

            final_feats = torch.cat((feats, updated_interpolated_feats), dim=0)


        elif case == 3:
            extrapolated_feats = torch.empty_like(feats)
            for i in range(feats.shape[0] - patch_gap * image_gap):
                if i + patch_gap * image_gap < feats.shape[0]:
                    feat1 = feats[i]
                    feat2 = feats[i + patch_gap * image_gap]
                    extrapolated_feat = (1 + lambda_value) * feat1 - lambda_value * feat2
                    extrapolated_feats[i] = extrapolated_feat


            updated_extrapolated_feats = extrapolated_feats[:feats.shape[0] - patch_gap * image_gap]
            final_feats = torch.cat((feats, updated_extrapolated_feats), dim=0)


        elif case == 5:
            interpolated_feats = torch.empty_like(feats)
            extrapolated_feats = torch.empty_like(feats)

            for i in range(feats.shape[0] - patch_gap * image_gap):
                if i + patch_gap * image_gap < feats.shape[0]:
                    feat1 = feats[i]
                    feat2 = feats[i + patch_gap * image_gap]


                    interpolated_feat = (1 - lambda_value) * feat1 + lambda_value * feat2
                    interpolated_feats[i] = interpolated_feat


                    extrapolated_feat = (1 + lambda_value) * feat1 - lambda_value * feat2
                    extrapolated_feats[i] = extrapolated_feat


            updated_interpolated_feats = interpolated_feats[:feats.shape[0] - patch_gap * image_gap]
            updated_extrapolated_feats = extrapolated_feats[:feats.shape[0] - patch_gap * image_gap]




            final_feats = torch.cat((updated_interpolated_feats, updated_extrapolated_feats), dim=0)


        elif case == 6:


            noise_idxs = torch.randint(0, self.mix_noise, (feats.shape[0],), device=self.device)
            noise_one_hot = torch.nn.functional.one_hot(noise_idxs, num_classes=self.mix_noise).to(self.device)
            noise = torch.stack([
                torch.normal(0, self.noise_std * 1.1 ** k, feats.shape, device=self.device)
                for k in range(self.mix_noise)
            ], dim=1)
            noise = (noise * noise_one_hot.unsqueeze(-1)).sum(1)
            noise_feats = feats + noise


            interpolated_feats = torch.empty_like(noise_feats)
            for i in range(noise_feats.shape[0] - patch_gap * image_gap):
                if i + patch_gap * image_gap < noise_feats.shape[0]:
                    feat1 = noise_feats[i]
                    feat2 = noise_feats[i + patch_gap * image_gap]
                    interpolated_feats[i] = (1 - lambda_value) * feat1 + lambda_value * feat2
            interpolated_feats = interpolated_feats[:noise_feats.shape[0] - patch_gap * image_gap]


            extrapolated_feats = torch.empty_like(noise_feats)
            for i in range(noise_feats.shape[0] - patch_gap * image_gap):
                if i + patch_gap * image_gap < noise_feats.shape[0]:
                    feat1 = noise_feats[i]
                    feat2 = noise_feats[i + patch_gap * image_gap]
                    extrapolated_feats[i] = (1 + lambda_value) * feat1 - lambda_value * feat2
            extrapolated_feats = extrapolated_feats[:noise_feats.shape[0] - patch_gap * image_gap]


            final_feats = torch.cat((interpolated_feats, extrapolated_feats), dim=0)

            del noise_idxs, noise_one_hot, noise


        return final_feats

    def apply_feature_selection(self, feats: torch.Tensor, keep_ratio: float = 0.5, mode: str = 'both'):
        """Select patch rows by their mean or maximum across channels.

        Apply keep_ratio independently to each ranking. In both mode,
        the number of selected rows depends on overlap between the two
        top-k sets. In none mode, return all rows.
        """
        N, C = feats.shape
        k = max(1, int(N * keep_ratio))

        if mode == 'gap':
            pooled = feats.mean(dim=1)  # [N]
            _, topk_idx = torch.topk(pooled, k=k) # indices extract
            selected_feats = feats[topk_idx, :] # [k, C]
        elif mode == 'gmp':
            pooled = feats.amax(dim=1)  # [N]
            _, topk_idx = torch.topk(pooled, k=k)
            selected_feats = feats[topk_idx, :]
        elif mode == 'both':
            pooled_gap = feats.mean(dim=1)
            pooled_gmp = feats.amax(dim=1)

            _, topk_idx_gap = torch.topk(pooled_gap, k=k)
            _, topk_idx_gmp = torch.topk(pooled_gmp, k=k)

            topk_idx = torch.unique(torch.cat([topk_idx_gap, topk_idx_gmp], dim=0))
            selected_feats = feats[topk_idx, :]

        elif mode == 'none':
            selected_feats = feats
        else:
            raise ValueError("mode must be 'gap', 'gmp', 'both', or 'none'.")

        return selected_feats


    def embed(self, data):
        if isinstance(data, torch.utils.data.DataLoader):
            features = []
            for image in data:
                if isinstance(image, dict):
                    image = image["image"]
                    input_image = image.to(torch.float).to(self.device)
                with torch.no_grad():
                    features.append(self._embed(input_image))
            return features
        return self._embed(data)

    def _embed(self, images, detach=True, provide_patch_shapes=False, evaluation=False):
        """Returns feature embeddings for images."""

        B = len(images)

        if not evaluation and self.train_backbone:
            self.forward_modules["feature_aggregator"].train()
            features = self.forward_modules["feature_aggregator"](images, eval=evaluation)
        else:
            _ = self.forward_modules["feature_aggregator"].eval()
            with torch.no_grad():
                features = self.forward_modules["feature_aggregator"](images)

        features = [features[layer] for layer in self.layers_to_extract_from]

        for i, feat in enumerate(features):
            if len(feat.shape) == 3:
                B, L, C = feat.shape
                print("B, L, C: ", B,L,C)
                features[i] = feat.reshape(B, int(math.sqrt(L)), int(math.sqrt(L)), C).permute(0, 3, 1, 2)

        features = [
            self.patch_maker.patchify(x, return_spatial_info=True) for x in features
        ]

        patch_shapes = [x[1] for x in features]
        features = [x[0] for x in features]

        ref_num_patches = patch_shapes[0]

        for i in range(1, len(features)):
            _features = features[i]
            patch_dims = patch_shapes[i]


            _features = _features.reshape(
                _features.shape[0], patch_dims[0], patch_dims[1], *_features.shape[2:]
            )

            _features = _features.permute(0, -3, -2, -1, 1, 2)
            perm_base_shape = _features.shape
            _features = _features.reshape(-1, *_features.shape[-2:])
            _features = F.interpolate(
                _features.unsqueeze(1),
                size=(ref_num_patches[0], ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            _features = _features.squeeze(1)
            _features = _features.reshape(
                *perm_base_shape[:-2], ref_num_patches[0], ref_num_patches[1]
            )
            _features = _features.permute(0, -2, -1, 1, 2, 3)
            _features = _features.reshape(len(_features), -1, *_features.shape[-3:])
            features[i] = _features
        features = [x.reshape(-1, *x.shape[-3:]) for x in features]

        # As different feature backbones & patching provide differently
        # sized features, these are brought into the correct form here.
        features = self.forward_modules["preprocessing"](features) # pooling each feature to same channel and stack together
        features = self.forward_modules["preadapt_aggregator"](features) # further pooling


        return features, patch_shapes


    def test(self, training_data, test_data):
        ckpt_path = os.path.join(self.ckpt_dir, "ckpt.pth")
        print("Using ckpt:",ckpt_path)

        state_dict = {}
        if os.path.exists(ckpt_path):

            state_dict = torch.load(ckpt_path, map_location=self.device)
            if 'discriminator' in state_dict:
                self.discriminator.load_state_dict(state_dict['discriminator'])
                if "pre_projection" in state_dict:
                    self.pre_projection.load_state_dict(state_dict["pre_projection"])
            else:
                self.load_state_dict(state_dict, strict=False)

        all_scores_all_datasets = []
        test_timing = {
            "total_images": 0,
            "total_seconds": 0.0,
            "num_datasets": len(test_data),
        }
        for test_dataloader in test_data:
            LOGGER.info(f"Testing on dataset: {test_dataloader.name}")
            all_scores = []
            dataset_start_time = time.perf_counter()
            for batch in test_dataloader:


                if isinstance(batch, dict) and "image" in batch:
                    images = batch["image"]

                else:
                    LOGGER.error("Batch does not contain 'image'. Skipping this batch.")
                    continue

                batch_size = images.shape[0]
                scores, segmentations, features = self.predict(images)

                all_scores.extend(scores)
                test_timing["total_images"] += batch_size

            test_timing["total_seconds"] += time.perf_counter() - dataset_start_time

            test_data_name = getattr(test_dataloader, "name", "test_data")


            excel_path = os.path.join(self.model_dir, f'savefile/excel/{test_data_name}_scores.xlsx')
            os.makedirs(os.path.dirname(excel_path), exist_ok=True)
            scores_df = pd.DataFrame({"Scores": all_scores})
            scores_df.to_excel(excel_path, index=False)
            LOGGER.info(f"Scores saved at {excel_path}")
            all_scores_all_datasets.append(all_scores)

        savefile_path = os.path.join(self.model_dir, "savefile")
        confusion_script_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "evaluate_patient_level.py"
        )
        confusion_env = os.environ.copy()
        confusion_env["DAAD_CONFUSION_BASE_SAVE_PATH"] = savefile_path
        confusion_env["DAAD_TEST_TOTAL_IMAGES"] = str(test_timing["total_images"])
        confusion_env["DAAD_TEST_TOTAL_SECONDS"] = f"{test_timing['total_seconds']:.6f}"
        confusion_env["DAAD_TEST_NUM_DATASETS"] = str(test_timing["num_datasets"])
        subprocess.run([sys.executable, confusion_script_path], check=True, env=confusion_env)


        # Remove transient model artifacts after the report has been written.
        shutil.rmtree(self.model_dir, ignore_errors=True)
        models_parent = os.path.dirname(self.model_dir)
        if os.path.isdir(models_parent) and not os.listdir(models_parent):
            os.rmdir(models_parent)

        return all_scores_all_datasets

    def train(self, training_data, fake_data,  test_data):

        state_dict = {}
        ckpt_path = os.path.join(self.ckpt_dir, "ckpt.pth")
        if os.path.exists(ckpt_path):

            state_dict = torch.load(ckpt_path, map_location=self.device)
            if 'discriminator' in state_dict:
                self.discriminator.load_state_dict(state_dict['discriminator'])
                if "pre_projection" in state_dict:
                    self.pre_projection.load_state_dict(state_dict["pre_projection"])
            else:
                self.load_state_dict(state_dict, strict=False)


        def update_state_dict():
            """Capture the discriminator and feature adapter state."""
            state_dict["discriminator"] = OrderedDict({
                k: v.detach().cpu() for k, v in self.discriminator.state_dict().items()
            })
            if self.pre_proj > 0:
                state_dict["pre_projection"] = OrderedDict({
                    k: v.detach().cpu() for k, v in self.pre_projection.state_dict().items()
                })
            return state_dict


        best_loss = float("inf")
        patience = 3
        counter = 0
        best_state_dict = None
        min_delta = 1e-5


        loss_history = []

        start_time = time.time()

        for i_mepoch in range(self.meta_epochs):
            epoch_start_time = time.time()
            print(f"Epoch {i_mepoch + 1}/{self.meta_epochs}")


            all_loss = self._train_discriminator(training_data, fake_data)
            delta_loss = best_loss - all_loss


            loss_history.append(all_loss)


            if delta_loss > min_delta:
                best_loss = all_loss
                counter = 0
                best_state_dict = update_state_dict()
                torch.save(best_state_dict, ckpt_path)
                print(f"New best loss: {best_loss:.5f} at epoch {i_mepoch + 1}")
            else:
                counter += 1
                print(f"Early stopping counter: {counter}/{patience}")

            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time
            print(f"🔹 **Epoch {i_mepoch + 1} Time Taken: {epoch_duration:.2f} seconds**")

            if counter >= patience:
                print("Early stopping triggered. Restoring best model...")
                if best_state_dict is not None:
                    torch.save(best_state_dict, ckpt_path)
                    del best_state_dict
                    torch.cuda.empty_cache()
                break

            gc.collect()
            torch.cuda.empty_cache()


        total_duration = time.time() - start_time

        hours = total_duration // 3600
        minutes = (total_duration % 3600) // 60
        seconds = total_duration % 60


        print(f"🔹 **Total Training Time: {int(hours):02}:{int(minutes):02}:{int(seconds):02} (HH:MM:SS)**")


        plt.plot(range(1, len(loss_history) + 1), loss_history, label='Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss over Epochs (Linear Scale)')
        plt.legend()
        plt.grid(True)


        plt.tight_layout()

        loss_path = os.path.join(self.model_dir, 'loss')
        os.makedirs(loss_path, exist_ok=True)

        linear_loss_plot_path = os.path.join(loss_path, 'loss_plot_linear.png')
        plt.savefig(linear_loss_plot_path)
        print(f"Linear Loss plot saved to {linear_loss_plot_path}")
        plt.clf()
        plt.close()


        plt.plot(range(1, len(loss_history) + 1), loss_history, label='Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss over Epochs (Log Scale)')
        plt.legend()
        plt.grid(True)


        plt.yscale('log')

        plt.tight_layout()


        log_loss_plot_path = os.path.join(loss_path, 'loss_plot_log.png')
        plt.savefig(log_loss_plot_path)
        print(f"Log Loss plot saved to {log_loss_plot_path}")
        plt.clf()
        plt.close()


        loss_history_path = os.path.join(loss_path, 'loss_history.pkl')
        with open(loss_history_path, 'wb') as f:
            pickle.dump(loss_history, f)
        print(f"Loss history saved to {loss_history_path}")

    def _train_discriminator(self, input_data, fake_input_data):
        """Train the discriminator and feature adapter on the real and fake streams."""
        _ = self.forward_modules.eval()
        if self.pre_proj > 0:
            self.pre_projection.train()
        self.discriminator = self.discriminator.to(self.device)
        self.discriminator.train()

        LOGGER.info(f"Training discriminator...")
        with tqdm.tqdm(total=self.gan_epochs) as pbar:
            for i_epoch in range(self.gan_epochs):
                all_loss = []
                all_p_true = []
                all_p_fake = []


                # Feature Level Augmentation / Feature selection


                for data_item, fake_data_item in itertools.zip_longest(input_data, fake_input_data, fillvalue=None):

                    self.dsc_opt.zero_grad()
                    if self.pre_proj > 0:
                        self.proj_opt.zero_grad()

                    true_feats = None
                    fake_feats = None

                    # real
                    if data_item is not None:

                        img = data_item["image"]
                        img = img.to(torch.float).to(self.device)

                        if self.pre_proj > 0:
                            true_feats, patch_shapes = self._embed(img, evaluation=False)
                            patch_gap = patch_shapes[0][0] * patch_shapes[0][1]
                            true_feats = self.pre_projection(true_feats)
                        else:
                            true_feats = self._embed(img, evaluation=False)[0]


                        true_feats = self.apply_feature_augmentation(feats=true_feats, case=int(self.true_FLA), patch_gap=patch_gap,image_gap=self.image_gap)


                        true_feats = self.apply_feature_selection(feats=true_feats,keep_ratio=self.fs_keep_ratio,mode=self.fs_mode)


                    if fake_data_item is not None:
                        fake_img = fake_data_item["image"]
                        fake_img = fake_img.to(torch.float).to(self.device)

                        if self.pre_proj > 0:
                            false_feats, patch_shapes = self._embed(fake_img, evaluation=False)
                            patch_gap = patch_shapes[0][0] * patch_shapes[0][1]
                            false_feats = self.pre_projection(false_feats)
                        else:
                            false_feats = self._embed(fake_img, evaluation=False)[0]


                        fake_feats = self.apply_feature_augmentation(feats=false_feats, case=int(self.false_FLA), patch_gap=patch_gap,image_gap=self.image_gap)


                        fake_feats = self.apply_feature_selection(feats=fake_feats,keep_ratio=self.fs_keep_ratio,mode=self.fs_mode)


                    if true_feats is None and fake_feats is not None:
                        true_feats = torch.zeros((0, fake_feats.shape[1]), device=self.device)
                    elif true_feats is None:
                        continue

                    if fake_feats is None and true_feats is not None:
                        fake_feats = torch.zeros((0, true_feats.shape[1]), device=self.device)
                    elif fake_feats is None:
                        continue


                    scores = self.discriminator(torch.cat([true_feats, fake_feats]))
                    true_scores = scores[:len(true_feats)] if len(true_feats) > 0 else torch.tensor([], device=self.device)
                    fake_scores = scores[len(true_feats):] if len(fake_feats) > 0 else torch.tensor([], device=self.device)


                    th = self.dsc_margin


                    if len(true_scores) > 0:
                        p_true = (true_scores.detach() >= th).sum() / len(true_scores)
                        true_loss = torch.clip(true_scores + th, min=0)
                    else:
                        p_true = torch.tensor(0.0, device=self.device)
                        true_loss = torch.tensor(0.0, device=self.device)

                    if len(fake_scores) > 0:
                        p_fake = (fake_scores.detach() < -th).sum() / len(fake_scores)
                        fake_loss = torch.clip(-fake_scores + th, min=0)
                    else:
                        p_fake = torch.tensor(0.0, device=self.device)
                        fake_loss = torch.tensor(0.0, device=self.device)


                    self.logger.logger.add_scalar(f"p_true", p_true, self.logger.g_iter)
                    self.logger.logger.add_scalar(f"p_fake", p_fake, self.logger.g_iter)

                    loss = true_loss.mean() + fake_loss.mean()
                    if not torch.isnan(loss) and loss > 0:
                        self.logger.logger.add_scalar("loss", loss, self.logger.g_iter)
                        self.logger.step()
                        loss.backward()


                        if self.pre_proj > 0:
                            self.proj_opt.step()
                        if self.train_backbone:
                            self.backbone_opt.step()
                        self.dsc_opt.step()

                        all_loss.append(loss.detach().cpu().item())
                        all_p_true.append(p_true.detach().cpu().item())
                        all_p_fake.append(p_fake.detach().cpu().item())
                        # all_p_true.append(p_true.cpu().item())
                        # all_p_fake.append(p_fake.cpu().item())

                        del loss


                    torch.cuda.empty_cache()
                    gc.collect()



                if self.cos_lr:
                    self.dsc_schl.step()

                num_real = len(input_data)
                num_fake = len(fake_input_data)
                denom = num_real + num_fake

                all_loss = sum(all_loss) / denom
                all_p_true = sum(all_p_true) / num_real
                all_p_fake = sum(all_p_fake) / num_fake
                cur_lr = self.dsc_opt.state_dict()['param_groups'][0]['lr']

                pbar_str = f"epoch:{i_epoch} loss:{round(all_loss, 5)} "
                pbar_str += f"lr:{round(cur_lr, 6)}"
                pbar_str += f" p_true:{round(all_p_true, 3)} p_fake:{round(all_p_fake, 3)}"
                pbar.set_description_str(pbar_str)
                pbar.update(1)
        return all_loss


    def predict(self, data, prefix=""):
        if isinstance(data, torch.utils.data.DataLoader):
            return self._predict_dataloader(data, prefix)
        return self._predict(data)

    def _predict_dataloader(self, dataloader, prefix):
        """This function provides anomaly scores/maps for full dataloaders."""
        _ = self.forward_modules.eval()


        img_paths = []
        scores = []
        masks = []
        features = []
        labels_gt = []
        masks_gt = []
        from sklearn.manifold import TSNE

        with tqdm.tqdm(dataloader, desc="Inferring...", leave=False) as data_iterator:
            for data in data_iterator:
                if isinstance(data, dict):
                    labels_gt.extend(data["is_anomaly"].numpy().tolist())
                    if data.get("mask", None) is not None:
                        masks_gt.extend(data["mask"].numpy().tolist())
                    image = data["image"]
                    img_paths.extend(data['image_path'])
                _scores, _masks, _feats = self._predict(image)
                for score, mask, feat, is_anomaly in zip(_scores, _masks, _feats, data["is_anomaly"].numpy().tolist()):
                    scores.append(score)
                    masks.append(mask)

        return scores, masks, features, labels_gt, masks_gt

    def _predict(self, images):
        """Infer score and mask for a batch of images."""


        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images).float()
        images = images.to(self.device)
        _ = self.forward_modules.eval()

        batchsize = images.shape[0]
        if self.pre_proj > 0:
            self.pre_projection.eval()
        self.discriminator.eval()
        with torch.no_grad():
            features, patch_shapes = self._embed(images,
                                                 provide_patch_shapes=True, 
                                                 evaluation=True)
            if self.pre_proj > 0:
                features = self.pre_projection(features)


            patch_scores = image_scores = self.discriminator(features)
            patch_scores = patch_scores.cpu().numpy()
            image_scores = image_scores.cpu().numpy()

            image_scores = self.patch_maker.unpatch_scores(
                image_scores, batchsize=batchsize
            )
            image_scores = image_scores.reshape(*image_scores.shape[:2], -1)
            image_scores = self.patch_maker.score(image_scores)

            patch_scores = self.patch_maker.unpatch_scores(
                patch_scores, batchsize=batchsize
            )
            scales = patch_shapes[0]
            patch_scores = patch_scores.reshape(batchsize, scales[0], scales[1])
            features = features.reshape(batchsize, scales[0], scales[1], -1)
            masks, features = self.anomaly_segmentor.convert_to_segmentation(patch_scores, features)

        return list(image_scores), list(masks), list(features)

    @staticmethod
    def _params_file(filepath, prepend=""):
        return os.path.join(filepath, prepend + "params.pkl")

    def save_to_path(self, save_path: str, prepend: str = ""):
        LOGGER.info("Saving data.")
        self.anomaly_scorer.save(
            save_path, save_features_separately=False, prepend=prepend
        )
        params = {
            "backbone.name": self.backbone.name,
            "layers_to_extract_from": self.layers_to_extract_from,
            "input_shape": self.input_shape,
            "pretrain_embed_dimension": self.forward_modules[
                "preprocessing"
            ].output_dim,
            "target_embed_dimension": self.forward_modules[
                "preadapt_aggregator"
            ].target_dim,
            "patchsize": self.patch_maker.patchsize,
            "patchstride": self.patch_maker.stride,
            "anomaly_scorer_num_nn": self.anomaly_scorer.n_nearest_neighbours,
        }
        with open(self._params_file(save_path, prepend), "wb") as save_file:
            pickle.dump(params, save_file, pickle.HIGHEST_PROTOCOL)

    def save_segmentation_images(self, data, segmentations, scores):
        image_paths = [
            x[2] for x in data.dataset.data_to_iterate
        ]
        mask_paths = [
            x[3] for x in data.dataset.data_to_iterate
        ]

        def image_transform(image):
            in_std = np.array(
                data.dataset.transform_std
            ).reshape(-1, 1, 1)
            in_mean = np.array(
                data.dataset.transform_mean
            ).reshape(-1, 1, 1)
            image = data.dataset.transform_img(image)
            return np.clip(
                (image.numpy() * in_std + in_mean) * 255, 0, 255
            ).astype(np.uint8)

        def mask_transform(mask):
            return data.dataset.transform_mask(mask).numpy()

        plot_segmentation_images(
            './output',
            image_paths,
            segmentations,
            scores,
            mask_paths,
            image_transform=image_transform,
            mask_transform=mask_transform,
        )

# Image handling classes.
class PatchMaker:

    def __init__(self, patchsize, top_k=0, stride=None):
        self.patchsize = patchsize
        self.stride = stride
        self.top_k = top_k

    def patchify(self, features, return_spatial_info=False):
        """Convert a feature map into patches.
        Args:
            x: [torch.Tensor, bs x c x w x h]
        Returns:
            x: [torch.Tensor, bs * w//stride * h//stride, c, patchsize,
            patchsize]
        """
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(
            kernel_size=self.patchsize, stride=self.stride, padding=padding, dilation=1
        )
        unfolded_features = unfolder(features)

        number_of_total_patches = []
        for s in features.shape[-2:]:
            n_patches = (
                s + 2 * padding - 1 * (self.patchsize - 1) - 1
            ) / self.stride + 1
            number_of_total_patches.append(int(n_patches))

        unfolded_features = unfolded_features.reshape(
            *features.shape[:2], self.patchsize, self.patchsize, -1
        )
        unfolded_features = unfolded_features.permute(0, 4, 1, 2, 3)

        if return_spatial_info:
            return unfolded_features, number_of_total_patches
        return unfolded_features

    def unpatch_scores(self, x, batchsize):

        return x.reshape(batchsize, -1, *x.shape[1:])

    def score(self, x):
        was_numpy = False
        if isinstance(x, np.ndarray):
            was_numpy = True
            x = torch.from_numpy(x)
        while x.ndim > 2:
            x = torch.max(x, dim=-1).values
        if x.ndim == 2:
            if self.top_k > 1:
                x = torch.topk(x, self.top_k, dim=1).values.mean(1)
            else:
                x = torch.max(x, dim=1).values
        if was_numpy:
            return x.numpy()
        return x


# Compatibility alias for project-facing DAAD naming.
DAAD = SimpleNet
