
# DAAD: CTCA anomaly detection experiments built on the SimpleNet codebase.
# Original SimpleNet source: https://github.com/DonaldRR/SimpleNet
# See LICENSE and third_party/patchcore for license and attribution details.
# The script is based on the code of PatchCore (https://github.com/amazon-science/patchcore-inspection)


import logging
import os
import sys
import click
import numpy as np
import torch

sys.path.append("src")
import backbones
import common
import metrics
import simplenet 
import utils
import random
import time
LOGGER = logging.getLogger(__name__)

_DATASETS = {
    "CTCA": ["datasets.mvtec", "MVTecDataset"],
}


@click.group(chain=True)
@click.option("--results_path", type=str, default="./results")
@click.option("--gpu", type=int, default=[0,1], multiple=True, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--log_group", type=str,default="daad_ctca")
@click.option("--log_project", type=str, default="CTCA")
@click.option("--run_name", type=str, default="run")
@click.option("--test", is_flag=True,  default=False)
@click.option("--save_segmentation_images", is_flag=True, default=True, show_default=True)
def main(**kwargs):
    pass


@main.result_callback()
def run(
    methods,
    results_path,
    gpu,
    seed,
    log_group,
    log_project,
    run_name,
    test,
    save_segmentation_images
):
    methods = {key: item for (key, item) in methods}

    net_config = getattr(methods["get_simplenet"], "folder_config", {})
    dataset_config = getattr(methods["get_dataloaders"], "folder_config", {})
    base_run_name = run_name
    if base_run_name == "run":
        base_run_name = ""
    elif base_run_name.startswith("run_"):
        base_run_name = base_run_name[len("run_"):]

    condition_parts = []
    if dataset_config:
        if "cv_fold" in dataset_config and "cv_num_folds" in dataset_config:
            condition_parts.append(f"CVfold{dataset_config['cv_fold']}of{dataset_config['cv_num_folds']}")
        if dataset_config["real_aug"] == dataset_config["fake_aug"]:
            condition_parts.append(f"ILA{dataset_config['real_aug']}")
        else:
            condition_parts.extend([
                f"realaug{dataset_config['real_aug']}",
                f"fakeaug{dataset_config['fake_aug']}",
            ])
    if net_config:
        condition_parts.extend([
            f"truefla{net_config['true_fla']}",
            f"fakefla{net_config['false_fla']}",
            f"FS{net_config['fs_mode']}",
        ])
    condition_name = "_".join(condition_parts)
    if base_run_name and condition_name:
        run_name = f"{base_run_name}_{condition_name}"
    elif condition_name:
        run_name = condition_name
    else:
        run_name = base_run_name
    LOGGER.info(f"Run folder name: {run_name}")


    run_save_path = utils.create_storage_folder(
        results_path, log_project, log_group, run_name, mode="overwrite"
    )


    list_of_dataloaders = methods["get_dataloaders"](seed)

    device = utils.set_torch_device(gpu)


    for dataloader_count, dataloaders in enumerate(list_of_dataloaders): # only CTCA
        LOGGER.info(
            "Evaluating dataset [{}] ({}/{})...".format(
                dataloaders["training"].name,
                dataloader_count + 1,
                len(list_of_dataloaders),
            )
        )

        utils.fix_seeds(seed, device)

        dataset_name = dataloaders["training"].name

        imagesize = dataloaders["training"].dataset.imagesize
        simplenet_list = methods["get_simplenet"](imagesize, device)

        models_dir = os.path.join(run_save_path, "models")
        os.makedirs(models_dir, exist_ok=True)


        for i, daad_model in enumerate(simplenet_list):
            torch.cuda.empty_cache()

            if daad_model.backbone.seed is not None:
                utils.fix_seeds(daad_model.backbone.seed, device)
            LOGGER.info(
                "Training models ({}/{})".format(i + 1, len(simplenet_list))
            )


            daad_model.set_model_dir(os.path.join(models_dir, f"{i}"), dataset_name)

            if not test:
                daad_model.train(dataloaders["training"], dataloaders["fake"], dataloaders["testing"])
                daad_model.test(dataloaders["training"], dataloaders["testing"])
            else:
                print("Start testing mode")
                daad_model.test(dataloaders["training"], dataloaders["testing"])


        LOGGER.info("\n\n-----\n")


@main.command("net")
@click.option("--backbone_names", "-b", type=str, multiple=True, default=["resnet18"])
@click.option("--layers_to_extract_from", "-le", type=str, multiple=True)
@click.option("--pretrain_embed_dimension", type=int, default=256)
@click.option("--target_embed_dimension", type=int, default=256)
@click.option("--patchsize", type=int, default=3)
@click.option("--embedding_size", type=int, default=64)
@click.option("--meta_epochs", type=int, default=10)
@click.option("--aed_meta_epochs", type=int, default=1)
@click.option("--gan_epochs", type=int, default=4)
@click.option("--dsc_layers", type=int, default=2)
@click.option("--dsc_hidden", type=int, default=256)
@click.option("--noise_std", type=float, default=0.015)
@click.option("--dsc_margin", type=float, default=0.5)
@click.option("--dsc_lr", type=float, default=0.0002)
@click.option("--auto_noise", type=float, default=0)
@click.option("--train_backbone", is_flag=True)
@click.option("--cos_lr", is_flag=True)
@click.option("--pre_proj", type=int, default=1)
@click.option("--proj_layer_type", type=int, default=0)
@click.option("--mix_noise", type=int, default=1)
@click.option("--patchstride", type=int, default=6)
@click.option("--false_fla", type=click.Choice(["0", "1", "2", "3", "5", "6"]), default="1")
@click.option("--true_fla", type=click.Choice(["0", "1", "2", "3", "5", "6"]), default="1")
@click.option("--fs_keep_ratio", type=float, default=0.5, help="Top-k ratio applied independently to each pooling ranking.")
@click.option("--fs_mode", type=click.Choice(["gap", "gmp", "both", "none"], case_sensitive=False), default="both", help="Feature selection mode.")
@click.option("--image_gap", type=int, default=5, help="Image offset used in feature-level augmentation.")
def net(
    backbone_names,
    layers_to_extract_from,
    pretrain_embed_dimension,
    target_embed_dimension,
    patchsize,
    patchstride,
    embedding_size,
    meta_epochs,
    aed_meta_epochs,
    gan_epochs,
    noise_std,
    dsc_layers, 
    dsc_hidden,
    dsc_margin,
    dsc_lr,
    auto_noise,
    train_backbone,
    cos_lr,
    pre_proj,
    proj_layer_type,
    mix_noise,
    false_fla,
    true_fla,
    fs_keep_ratio,
    fs_mode,
    image_gap,
):
    fs_mode = fs_mode.lower()
    backbone_names = list(backbone_names)
    if len(backbone_names) > 1:
        layers_to_extract_from_coll = [[] for _ in range(len(backbone_names))]
        for layer in layers_to_extract_from:
            idx = int(layer.split(".")[0])
            layer = ".".join(layer.split(".")[1:])
            layers_to_extract_from_coll[idx].append(layer)
    else:
        layers_to_extract_from_coll = [layers_to_extract_from]

    def get_simplenet(input_shape, device):
        simplenets = []
        for backbone_name, layers_to_extract_from in zip(
            backbone_names, layers_to_extract_from_coll
        ):
            backbone_seed = None
            if ".seed-" in backbone_name:
                backbone_name, backbone_seed = backbone_name.split(".seed-")[0], int(
                    backbone_name.split("-")[-1]
                )
            backbone = backbones.load(backbone_name)
            backbone.name, backbone.seed = backbone_name, backbone_seed

            simplenet_inst = simplenet.SimpleNet(device)
            simplenet_inst.load(
                backbone=backbone,
                layers_to_extract_from=layers_to_extract_from,
                device=device,
                input_shape=input_shape,
                pretrain_embed_dimension=pretrain_embed_dimension,
                target_embed_dimension=target_embed_dimension,
                patchsize=patchsize,
                patchstride=patchstride,
                embedding_size=embedding_size,
                meta_epochs=meta_epochs,
                aed_meta_epochs=aed_meta_epochs,
                gan_epochs=gan_epochs,
                noise_std=noise_std,
                dsc_layers=dsc_layers,
                dsc_hidden=dsc_hidden,
                dsc_margin=dsc_margin,
                dsc_lr=dsc_lr,
                auto_noise=auto_noise,
                train_backbone=train_backbone,
                cos_lr=cos_lr,
                pre_proj=pre_proj,
                proj_layer_type=proj_layer_type,
                mix_noise=mix_noise,
                false_FLA=false_fla,
                true_FLA=true_fla,
                fs_keep_ratio=fs_keep_ratio,
                fs_mode=fs_mode,
                image_gap=image_gap,
            )
            simplenets.append(simplenet_inst)
        return simplenets

    false_fla = int(false_fla)
    true_fla = int(true_fla)

    def fla_to_str(fla_code):
        if fla_code == 0:
            return "Original features"
        elif fla_code == 1:
            return "Features with noise"
        elif fla_code == 2:
            return "Original and interpolated features"
        elif fla_code == 3:
            return "Original and extrapolated features"
        elif fla_code == 5:
            return "Interpolation and extrapolation"
        elif fla_code == 6:
            return "Interpolation and extrapolation of noisy features"
        else:
            return "Unknown FLA code"

    print(f"[Fake FLA] {false_fla}: {fla_to_str(false_fla)}")
    print(f"[Real FLA] {true_fla}: {fla_to_str(true_fla)}")
    print(f"[Image gap] image_gap: {image_gap}")

    print(f"[Feature selection] mode: {fs_mode}, keep_ratio: {fs_keep_ratio}, ")

    get_simplenet.folder_config = {
        "true_fla": true_fla,
        "false_fla": false_fla,
        "fs_mode": fs_mode,
    }

    return ("get_simplenet", get_simplenet)


@main.command("dataset")
@click.argument("name", type=str, default="CTCA")
@click.argument("data_path", type=click.Path(exists=True, file_okay=False), default="./CTCA_8")
@click.option("--subdatasets", "-d", multiple=True, type=str)
@click.option("--train_val_split", type=float, default=1, show_default=True)
@click.option("--batch_size", default=1024, type=int, show_default=True)
@click.option("--num_workers", default=2, type=int, show_default=True)
@click.option("--resize", default=64, type=int, show_default=True)
@click.option("--imagesize", default=64, type=int, show_default=True)

@click.option("--rotate_degrees", default=0, type=int)
@click.option("--translate", default=0, type=float)
@click.option("--scale", default=0,type=float)
@click.option("--brightness", default=0.0, type=float)
@click.option("--contrast", default=0.0, type=float)
@click.option("--hflip", default=0.0, type=float)
@click.option("--vflip", default=0.0, type=float)

@click.option("--saturation", default=0.0, type=float)
@click.option("--gray", default=0.0, type=float)

@click.option("--fake_aug", default=0, type=int, show_default=True)
@click.option("--real_aug", default=0, type=int, show_default=True)
@click.option("--cv_fold", default=1, type=int, show_default=True, help="Normal-only cross-validation fold index. 1-based.")
@click.option("--cv_num_folds", default=4, type=int, show_default=True, help="Number of normal-only cross-validation folds.")
def dataset(
    name,
    data_path,
    subdatasets,
    train_val_split,
    batch_size,
    resize,
    imagesize,
    num_workers,
    rotate_degrees,
    translate,
    scale,
    brightness,
    contrast,
    saturation,
    gray,
    hflip,
    vflip,
    real_aug,
    fake_aug,
    cv_fold,
    cv_num_folds,
):
    dataset_info = _DATASETS[name]
    dataset_library = __import__(dataset_info[0], fromlist=[dataset_info[1]])

    def get_dataloaders(seed):
        dataloaders = []
        normal_subdatasets = [f"N_{idx}" for idx in range(1, 21)]
        disease_subdatasets = [f"D_{idx}" for idx in range(1, 21)]

        if cv_num_folds <= 0:
            raise click.ClickException("--cv_num_folds must be greater than 0.")
        if cv_fold < 1 or cv_fold > cv_num_folds:
            raise click.ClickException(f"--cv_fold must be between 1 and {cv_num_folds}.")
        if len(normal_subdatasets) % cv_num_folds != 0:
            raise click.ClickException("The number of normal subdatasets must be divisible by --cv_num_folds.")

        fold_size = len(normal_subdatasets) // cv_num_folds
        test_start = (cv_fold - 1) * fold_size
        test_end = test_start + fold_size
        test_normals = normal_subdatasets[test_start:test_end]
        train_normals = normal_subdatasets[:test_start] + normal_subdatasets[test_end:]
        subdatasets = disease_subdatasets + test_normals

        train_classnames = [f"test/{normal_name}" for normal_name in train_normals]
        LOGGER.info(
            f"CV fold {cv_fold}/{cv_num_folds}: train_normal={train_normals}, "
            f"test_normal={test_normals}, test_disease={disease_subdatasets}"
        )

        train_dataset = dataset_library.__dict__[dataset_info[1]](
            data_path,
            classname=train_classnames,
            resize=resize,
            train_val_split=train_val_split,
            imagesize=imagesize,
            split=dataset_library.DatasetSplit.TRAIN,
            seed=seed,
            rotate_degrees=rotate_degrees,
            translate=translate,
            brightness_factor=brightness,
            contrast_factor=contrast,
            saturation_factor=saturation,
            gray_p=gray,
            h_flip_p=hflip,
            v_flip_p=vflip,
            scale=scale,
            real_aug=real_aug,
            fake_aug=0,
        )

        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,

            pin_memory=True,
        )
        LOGGER.info(f"Dataset: train_real={len(train_dataset)} ")
        train_dataloader.name = name

        val_dataset = dataset_library.__dict__[dataset_info[1]](
            data_path,
            classname=train_classnames,
            resize=resize,
            train_val_split=train_val_split,
            imagesize=imagesize,
            split=dataset_library.DatasetSplit.TRAIN,
            seed=seed,
            fake_aug = fake_aug,
            real_aug=0,
        )
        fake_dataloader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,

            pin_memory=True,
        )

        LOGGER.info(f"Dataset: train_fake={len(val_dataset)} ")



        test_dataloaders = []

        for subdataset in subdatasets:


            test_dataset = dataset_library.__dict__[dataset_info[1]](
                data_path,
                classname='test/'+subdataset,
                resize=resize,
                imagesize=imagesize,
                split=dataset_library.DatasetSplit.TEST,
                seed=seed,
            )


            test_dataloader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,

                pin_memory=True,
            )
            test_dataloader.name = subdataset
            test_dataloaders.append(test_dataloader)

            LOGGER.info(f"Dataset: test= {subdataset} {len(test_dataset)}")


        dataloader_dict = {
            "training": train_dataloader,
            "fake": fake_dataloader,
            "testing": test_dataloaders,
        }


        dataloaders.append(dataloader_dict)
        return dataloaders

    get_dataloaders.folder_config = {
        "real_aug": real_aug,
        "fake_aug": fake_aug,
        "cv_fold": cv_fold,
        "cv_num_folds": cv_num_folds,
    }

    return ("get_dataloaders", get_dataloaders)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    LOGGER.info("Command line arguments: {}".format(" ".join(sys.argv)))
    main()
