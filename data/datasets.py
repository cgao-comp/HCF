# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import io, os, pdb
import cv2, math, random
import numpy as np

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode
from pytorch_wavelets import DWTForward
from torch.nn.functional import unfold

ImageFile.LOAD_TRUNCATED_IMAGES = True

class RandomMask(object):
    def __init__(self, ratio=0.5, patch_size=16, p=0.5):
        """
        Args:
            ratio (float or tuple of float): If float, the ratio of the image to be masked.
                                             If tuple of float, random sample ratio between the two values.
            patch_size (int): the size of the mask (d*d).
        """
        if isinstance(ratio, float):
            self.fixed_ratio = True
            self.ratio = (ratio, ratio)
        elif isinstance(ratio, tuple) and len(ratio) == 2 and all(isinstance(r, float) for r in ratio):
            self.fixed_ratio = False
            self.ratio = ratio
        else:
            raise ValueError("Ratio must be a float or a tuple of two floats.")

        self.patch_size = patch_size
        self.p = p

    def __call__(self, tensor):

        if random.random() > self.p: return tensor

        _, h, w = tensor.shape
        mask = torch.ones((h, w), dtype=torch.float32)

        if self.fixed_ratio:
            ratio = self.ratio[0]
        else:
            ratio = random.uniform(self.ratio[0], self.ratio[1])

        # Calculate the number of masks needed
        num_masks = int((h * w * ratio) / (self.patch_size ** 2))

        # Generate non-overlapping random positions
        selected_positions = set()
        while len(selected_positions) < num_masks:
            top = random.randint(0, (h // self.patch_size) - 1) * self.patch_size
            left = random.randint(0, (w // self.patch_size) - 1) * self.patch_size
            selected_positions.add((top, left))

        for (top, left) in selected_positions:
            mask[top:top+self.patch_size, left:left+self.patch_size] = 0

        return tensor * mask.expand_as(tensor)


class EnergyBasedCrop(object):
    def __init__(self, size, wave='bior1.3'):
        """
        Args:
            size (int): Target size for cropping (both height and width)
            wave (str): Wavelet type for DWT
        """
        self.size = size
        self.wave = wave
        self.dwt = DWTForward(J=1, mode='symmetric', wave=wave)

    def compute_energy_map(self, img_tensor):
        """
        Compute energy map from wavelet coefficients
        """
        if len(img_tensor.shape) == 3:
            img_tensor = img_tensor.unsqueeze(0)
        
        # Apply DWT
        _, Yh = self.dwt(img_tensor)
        vert_coeffs = Yh[0][:, :, 2, :, :]
        energy = torch.sum(vert_coeffs**2, dim=1)  
        return energy.squeeze(0) 

    def find_best_crop(self, energy_map, target_size):
        h, w = energy_map.shape

        if target_size > h or target_size > w:
            raise ValueError(f"Window size {target_size} is larger than image size {h}x{w}")
        stride = max(target_size // 4, 16)
        energy_map_tensor = energy_map.unsqueeze(0).unsqueeze(0)  
        patches = unfold(energy_map_tensor, kernel_size=(target_size, target_size), stride=stride)
        window_energies = patches.sum(dim=1).squeeze()  
        max_index = window_energies.argmax().item()
        w_out = (w - target_size) // stride + 1
        y_index = max_index // w_out
        x_index = max_index % w_out
        best_y = y_index * stride
        best_x = x_index * stride
        return best_x, best_y

    def __call__(self, img):
        """
        Args:
            img (PIL Image): Image to be cropped
        Returns:
            PIL Image: Cropped image
        """
        img_tensor = transforms.ToTensor()(img)
        
        _, h, w = img_tensor.shape

        if h < self.size or w < self.size:
            pad_h = max(0, self.size - h)
            pad_w = max(0, self.size - w)
            padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
            img_tensor = transforms.functional.pad(img_tensor, padding, fill=0)
            _, h, w = img_tensor.shape 
        
        energy_map = self.compute_energy_map(img_tensor)
        x, y = self.find_best_crop(energy_map, self.size // 2)
        orig_y = int(y * 2)
        orig_x = int(x * 2)
        orig_y = min(max(orig_y, 0), h - self.size)
        orig_x = min(max(orig_x, 0), w - self.size)
        return transforms.functional.crop(img, orig_y, orig_x, self.size, self.size)


def Get_Transforms(args):

    size = args.input_size

    TRANSFORM_DICT = {
        'crop': {
            'train': [
                EnergyBasedCrop(size),
                transforms.RandomHorizontalFlip(),
            ],
            'eval': [
                EnergyBasedCrop(size),
            ],
        },
    }
    ori_img_transform = transforms.Compose([
        EnergyBasedCrop(size),
        transforms.ToTensor(),  
    ])
    transform_train, transform_eval = TRANSFORM_DICT[args.transform_mode]['train'], TRANSFORM_DICT[args.transform_mode]['eval']

    transform_train.extend([
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
        transforms.ToTensor(),
        RandomMask(ratio=(0.00, 0.75), patch_size=16, p=0.5),
    ])
    transform_eval.append(transforms.ToTensor())
    return transforms.Compose(transform_train), transforms.Compose(transform_eval), ori_img_transform


class TrainDataset(Dataset):

    def __init__(self, is_train, args):

        TRANSFORM = Get_Transforms(args)
        self.transform = TRANSFORM[0] if is_train else TRANSFORM[1]
        self.ori_img_transform = TRANSFORM[2]
        root = args.data_path if is_train else args.eval_data_path

        dataset_list = root.replace(' ', '').split(',')
        num_datasets = len(dataset_list)

        if num_datasets == 1:
            real_list, fake_list = self.get_real_and_fake_lists(dataset_list[0])
            self.data_list = real_list + fake_list
            if is_train:
                self.data_list = self.data_list[:int(args.data_ratio*len(self.data_list))]
            else:
                self.data_list = self.data_list[:int(args.eval_ratio*len(self.data_list))]
        else:
            self.data_list = []
            for dataset in dataset_list:
                real_list, fake_list = self.get_real_and_fake_lists(dataset)
                if is_train:
                    real_list = real_list[:int(args.data_ratio*len(real_list))]
                    fake_list = fake_list[:int(args.data_ratio*len(fake_list))]
                else:
                    real_list = real_list[:int(args.eval_ratio*len(real_list))]
                    fake_list = fake_list[:int(args.eval_ratio*len(fake_list))]
                self.data_list.extend(real_list + fake_list)
        random.shuffle(self.data_list)
    
    def get_image_paths(self, dir_path):
        image_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')
        image_paths = []
        for root, dirs, files in sorted(os.walk(dir_path)):
            for file in sorted(files):
                if file.lower().endswith(image_extensions):
                    image_paths.append(os.path.join(root, file))
        return image_paths

    def get_real_and_fake_lists(self, folder_path):
        real_list, fake_list = [], []
        for root, dirs, files in sorted(os.walk(folder_path, followlinks=True)):
            for dir_name in sorted(dirs):
                if dir_name == "0_real":
                    real_dir_path = os.path.join(root, dir_name)
                    real_list.extend([{"image_path": image_path, "label" : 0} for image_path in self.get_image_paths(real_dir_path)])
                elif dir_name == "1_fake":
                    fake_dir_path = os.path.join(root, dir_name)
                    fake_list.extend([{"image_path": image_path, "label" : 1} for image_path in self.get_image_paths(fake_dir_path)])
        return real_list, fake_list

    def __len__(self):

        return len(self.data_list)

    def __getitem__(self, index):
        
        sample = self.data_list[index]
        image_path, targets = sample['image_path'], sample['label']
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image)
        return image, torch.tensor(int(targets))


class CNNSpotDataset(Dataset):
    def __init__(self, is_train, args, number_restrict=False):
        TRANSFORM = Get_Transforms(args)
        self.transform = TRANSFORM[0] if is_train else TRANSFORM[1]
        self.ori_img_transform = TRANSFORM[2]
        root = args.data_path if is_train else args.eval_data_path
        self.is_train = is_train

        dataset_list = root.replace(' ', '').split(',')
        num_datasets = len(dataset_list)

        if num_datasets == 1:
            real_list, fake_list = self.get_real_and_fake_lists(dataset_list[0], number_restrict)
            self.data_list = real_list + fake_list
            random.shuffle(self.data_list)
            if is_train:
                self.data_list = self.data_list[:int(args.data_ratio*len(self.data_list))]
            else:
                self.data_list = self.data_list[:int(args.eval_ratio*len(self.data_list))]
        else:
            self.data_list = []
            for dataset in dataset_list:
                real_list, fake_list = self.get_real_and_fake_lists(dataset, number_restrict)
                if is_train:
                    real_list = real_list[:int(args.data_ratio*len(real_list))]
                    fake_list = fake_list[:int(args.data_ratio*len(fake_list))]
                else:
                    real_list = real_list[:int(args.eval_ratio*len(real_list))]
                    fake_list = fake_list[:int(args.eval_ratio*len(fake_list))]
                self.data_list.extend(real_list + fake_list)

        random.shuffle(self.data_list)
        print(f"数据集加载完成：")
        print(f"- 总样本数：{len(self.data_list)}") 
        real_count = sum(1 for sample in self.data_list if sample['label'] == 0)
        fake_count = sum(1 for sample in self.data_list if sample['label'] == 1)
        print(f"- 真实图像：{real_count}")
        print(f"- 生成图像：{fake_count}")  

    def get_image_paths(self, dir_path):
        image_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')
        image_paths = []
        for root, dirs, files in sorted(os.walk(dir_path)):
            for file in sorted(files):
                if file.lower().endswith(image_extensions):
                    image_paths.append(os.path.join(root, file))
        return image_paths

    def get_real_and_fake_lists(self, folder_path, number_restrict=False):
        real_list, fake_list = [], []
        if 'GenImage' in folder_path:
            real_dir_path = os.path.join(folder_path, '0_real')
            fake_dir_path = os.path.join(folder_path, '1_fake')
            all_real_images = [{"image_path": image_path, "label": 0} for image_path in self.get_image_paths(real_dir_path)]
            all_fake_images = [{"image_path": image_path, "label": 1} for image_path in self.get_image_paths(fake_dir_path)]
            if len(all_real_images) > 300 and number_restrict:
                real_list.extend(random.sample(all_real_images, 300))
                fake_list.extend(random.sample(all_fake_images, 300))
            else:
                real_list.extend(all_real_images)
                fake_list.extend(all_fake_images)
        split = True
        for root, dirs, files in sorted(os.walk(folder_path, followlinks=True)):
            if split is True:
                for dir_name in sorted(dirs):
                    if dir_name == "0_real":
                        included_categories = {'car', 'cat', 'chair', 'horse', 'VQDM', 'gaugan', 'cyclegan', 'stargan', 'Glide', 'progan', 'stylegan', 'stable_diffusion_v_1_5', 'wukong', 'DALLE2', 'ADM', 'Midjourney', 'stable_diffusion_v_1_4', 'stylegan2', 'biggan'}
                        if  any(category in root for category in included_categories):
                            real_dir_path = os.path.join(root, dir_name)
                            all_real_images = [{"image_path": image_path, "label": 0} for image_path in self.get_image_paths(real_dir_path)]
                            if len(all_real_images) > 300 and number_restrict:
                                real_list.extend(random.sample(all_real_images, 300))
                            else:
                                real_list.extend(all_real_images)
                    elif dir_name == "1_fake":
                        included_categories = {'car', 'cat', 'chair', 'horse', 'VQDM', 'gaugan', 'cyclegan', 'stargan', 'Glide', 'progan', 'stylegan', 'stable_diffusion_v_1_5', 'wukong', 'DALLE2', 'ADM', 'Midjourney', 'stable_diffusion_v_1_4', 'stylegan2', 'biggan'}
                        if any(category in root for category in included_categories):
                            fake_dir_path = os.path.join(root, dir_name)
                            all_fake_images = [{"image_path": image_path, "label": 1} for image_path in self.get_image_paths(fake_dir_path)]
                            if len(all_fake_images) > 300 and number_restrict:
                                fake_list.extend(random.sample(all_fake_images, 300))
                            else:
                                fake_list.extend(all_fake_images)
            else:
                for dir_name in sorted(dirs):
                    if dir_name == "0_real":
                        real_dir_path = os.path.join(root, dir_name)
                        all_real_images = [{"image_path": image_path, "label": 0} for image_path in self.get_image_paths(real_dir_path)]
                        if len(all_real_images) > 300 and number_restrict:
                            real_list.extend(random.sample(all_real_images, 300))
                        else:
                            real_list.extend(all_real_images)
                    elif dir_name == "1_fake":
                        fake_dir_path = os.path.join(root, dir_name)
                        all_fake_images = [{"image_path": image_path, "label": 1} for image_path in self.get_image_paths(fake_dir_path)]
                        if len(all_fake_images) > 300 and number_restrict:
                            fake_list.extend(random.sample(all_fake_images, 300))
                        else:
                            fake_list.extend(all_fake_images)
        return real_list, fake_list

    def __len__(self):

        return len(self.data_list)

    def __getitem__(self, index):
        sample = self.data_list[index]
        image_path, targets = sample['image_path'], sample['label']
        image = Image.open(image_path).convert('RGB')
        img_tensor = self.ori_img_transform(image)
        if self.is_train:
            aug_img = self.transform(image)
            return torch.stack([img_tensor, aug_img]), torch.tensor(int(targets))
        else:
            img_tensor = self.transform(image)
            return img_tensor, torch.tensor(int(targets))
        