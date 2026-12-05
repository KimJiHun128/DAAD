import os
from enum import Enum
import random
import torchvision.transforms as transforms
import PIL
import torch
from torchvision import transforms
import numpy as np
from PIL import Image
_CLASSNAMES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DatasetSplit(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"

def salt_noise(image, salt_prob=0.01, min_block_size=5, max_block_size=10, max_noise=4):

    if random.random() < 0.5:
        np_image = np.array(image)
        center_x, center_y = np_image.shape[0] // 2, np_image.shape[1] // 2
        start_x, start_y = center_x - 18, center_y - 18

        for _ in range(random.randint(1, max_noise)):
            block_size = random.randint(min_block_size, max_block_size)
            x = random.randint(start_x, start_x + 36 - block_size)
            y = random.randint(start_y, start_y + 36 - block_size)
            np_image[x:x + block_size, y:y + block_size, :] = 255
        return Image.fromarray(np_image)
    else:
        return image


def pepper_noise(image, pepper_prob=0.01, min_block_size=5, max_block_size=10, max_noise=4):

    if random.random() < 0.5:
        np_image = np.array(image)
        center_x, center_y = np_image.shape[0] // 2, np_image.shape[1] // 2
        start_x, start_y = center_x - 18, center_y - 18

        for _ in range(random.randint(1, max_noise)):
            block_size = random.randint(min_block_size, max_block_size)
            x = random.randint(start_x, start_x + 36 - block_size)
            y = random.randint(start_y, start_y + 36 - block_size)
            np_image[x:x + block_size, y:y + block_size, :] = 0
        return Image.fromarray(np_image)
    else:
        return image

def apply_loma(image, p=0.5, r_min=12, r_max=18, a_min=1, a_max=3):
    """Apply a random local elliptical distortion to an RGB image."""

    if np.random.rand() > p:
        return image
    image = np.array(image)
    H, W, C = image.shape
    xc = np.random.randint(int(W * 0.15), int(W * 0.85))
    yc = np.random.randint(int(H * 0.15), int(H * 0.85))

    r = np.random.randint(r_min, r_max + 1)

    if np.random.rand() > 0.5:
        ax = np.random.uniform(a_min, a_max)
        ay = 1.0
    else:
        ax = 1.0
        ay = np.random.uniform(a_min, a_max)

    new_image = image.copy()
    for i in range(H):
        for j in range(W):

            if ax * ((j - xc) ** 2) + ay * ((i - yc) ** 2) < r ** 2:
                d = np.sqrt((j - xc) ** 2 + (i - yc) ** 2)
                xo = int((d / r) * (j - xc) + xc)
                yo = int((d / r) * (i - yc) + yc)

                if 0 <= xo < W and 0 <= yo < H:
                    new_image[i, j] = image[yo, xo]
    return Image.fromarray(new_image)


class MVTecDataset(torch.utils.data.Dataset):
    """
    CTCA dataset loader.

    The class name is kept as MVTecDataset for compatibility with the original
    SimpleNet entrypoint.
    """

    def __init__(
        self,
        source,
        classname,
        resize=256,
        imagesize=224,
        split=DatasetSplit.TRAIN,
        train_val_split=1.0,
        rotate_degrees=0,
        translate=0,
        brightness_factor=0,
        contrast_factor=0,
        saturation_factor=0,
        gray_p=0,
        h_flip_p=0,
        v_flip_p=0,
        scale=0,
        fake_aug = 0,
        real_aug = 0,
        **kwargs,
    ):
        """
        Args:
            source: [str]. Path to the CTCA data folder.
            classname: [str or list[str] or None]. CTCA patient folder(s) to
                       load. If None, the original MVTec class list is used for
                       compatibility only.
            resize: [int]. (Square) Size the loaded image initially gets
                    resized to.
            imagesize: [int]. (Square) Size the resized loaded image gets
                       (center-)cropped to.
            split: [enum-option]. Indicates if training or test split of the
                   data should be used. Has to be an option taken from
                   DatasetSplit.
        """
        super().__init__()
        self.source = source
        self.split = split
        self.fake_aug = fake_aug
        self.real_aug = real_aug
        if classname is None:
            self.classnames_to_use = _CLASSNAMES
        elif isinstance(classname, (list, tuple)):
            self.classnames_to_use = list(classname)
        else:
            self.classnames_to_use = [classname]
        self.train_val_split = train_val_split

        self.transform_std = IMAGENET_STD
        self.transform_mean = IMAGENET_MEAN

        self.imgpaths_per_class, self.data_to_iterate = self.get_image_data()

        def get_base_transform(resize):
            return [transforms.Resize(resize)]

        def get_tensor_transform(imagesize):
            return [
                transforms.CenterCrop(imagesize),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]

        def get_fake_augmentations():
            return [
                lambda x: salt_noise(x, salt_prob=0.01),
                lambda x: pepper_noise(x, pepper_prob=0.01),
                lambda x: apply_loma(x, p=0.5),
                transforms.ElasticTransform(alpha=40.0, sigma=3.0, interpolation=transforms.InterpolationMode.BILINEAR,
                                            fill=0),
            ]

        def get_real_augmentations(rotate_degrees, translate, scale, brightness_factor, contrast_factor, h_flip_p,
                                   v_flip_p):
            return [
                transforms.ColorJitter(brightness=brightness_factor, contrast=contrast_factor),
                transforms.RandomHorizontalFlip(h_flip_p),
                transforms.RandomVerticalFlip(v_flip_p),
                transforms.RandomAffine(rotate_degrees,
                                        translate=(translate, translate),
                                        scale=(1.0 - scale, 1.0 + scale),
                                        interpolation=transforms.InterpolationMode.BILINEAR),
            ]


        self.transform_img = []

        self.transform_img += get_base_transform(resize)

        if self.fake_aug == 1:
            print("[INFO] Fake image augmentation enabled")
            self.transform_img += get_fake_augmentations()

        if real_aug == 1:
            print("[INFO] Real image augmentation enabled")
            self.transform_img += get_real_augmentations(rotate_degrees, translate, scale, brightness_factor,
                                                         contrast_factor, h_flip_p, v_flip_p)

        self.transform_img += get_tensor_transform(imagesize)
        self.transform_img = transforms.Compose(self.transform_img)

        self.transform_mask = transforms.Compose([
            transforms.Resize(resize),
            transforms.CenterCrop(imagesize),
            transforms.ToTensor(),
        ])

        self.transform_mask = transforms.Compose(self.transform_mask)

        self.imagesize = (3, imagesize, imagesize)

    def __getitem__(self, idx):
        classname, anomaly, image_path, mask_path = self.data_to_iterate[idx]
        image = PIL.Image.open(image_path).convert("RGB")
        image = self.transform_img(image)

        if self.split == DatasetSplit.TEST and mask_path is not None:
            mask = PIL.Image.open(mask_path)
            mask = self.transform_mask(mask)
        else:
            mask = torch.zeros([1, *image.size()[1:]])

        class_basename = os.path.basename(classname)
        is_anomaly = int(class_basename.startswith("D_"))

        return {
            "image": image,
            "mask": mask,
            "classname": classname,
            "anomaly": anomaly,
            "is_anomaly": is_anomaly,
            "image_name": "/".join(image_path.split("/")[-4:]),
            "image_path": image_path,
        }

    def __len__(self):
        return len(self.data_to_iterate)

    def get_image_data(self):
        imgpaths_per_class = {}
        maskpaths_per_class = {}

        for classname in self.classnames_to_use:
            classpath = os.path.join(self.source, classname)
            maskpath = os.path.join(self.source, classname, "ground_truth")

            imgpaths_per_class[classname] = {}
            maskpaths_per_class[classname] = {}


            image_files = sorted([f for f in os.listdir(classpath) if f.endswith(('.png', '.jpg', '.jpeg'))])


            imgpaths_per_class[classname]["test"] = [os.path.join(classpath, f) for f in image_files]


            if self.split == DatasetSplit.TEST:

                if os.path.exists(maskpath):
                    mask_files = sorted(os.listdir(maskpath))
                    maskpaths_per_class[classname]["test"] = [
                        os.path.join(maskpath, f) for f in mask_files
                    ]
                else:
                    maskpaths_per_class[classname]["test"] = []

            # Unrolls the data dictionary to an easy-to-iterate list.
            data_to_iterate = []
            for classname in sorted(imgpaths_per_class.keys()):
                for anomaly in sorted(imgpaths_per_class[classname].keys()):
                    for i, image_path in enumerate(imgpaths_per_class[classname][anomaly]):
                        data_tuple = [classname, anomaly, image_path]
                        if self.split == DatasetSplit.TEST and anomaly != "good":

                            if len(maskpaths_per_class[classname][anomaly]) > i:
                                data_tuple.append(maskpaths_per_class[classname][anomaly][i])
                            else:
                                data_tuple.append(None)
                        else:
                            data_tuple.append(None)
                        data_to_iterate.append(data_tuple)

        return imgpaths_per_class, data_to_iterate
