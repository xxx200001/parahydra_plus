import torch
import numpy as np
import random
import matplotlib.pyplot as plt
import sys
import copy
import torch.nn.functional as F

class Cutout(object):
    """Randomly mask out one or more patches from an image.

    Args:
        n_holes (int): Number of patches to cut out of each image.
        length (int): The length (in pixels) of each square patch.
    """
    def __init__(self, n_holes, length):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        """
        Args:
            img (Tensor): Tensor image of size (C, H, W).
        Returns:
            Tensor: Image with n_holes of dimension length x length cut out of it.
        """
        h = img.size(1)
        w = img.size(2)

        mask = np.ones((h, w), np.float32)

        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1: y2, x1: x2] = 0.

        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask

        return img
    
class CutMix:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        print(f'Using CutMix, alpha is {alpha}')
    def rand_bbox(self, size, lamb):
        # 获取图像的宽和高
        W = size[-1]
        H = size[-2]

        # 计算裁剪的宽和高
        cut_ratio = np.sqrt(1.0 - lamb)
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)

        # 随机生成裁剪的中心点
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        # 计算裁剪框的左上角和右下角坐标
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

    def cutmix(self, image_batch):
        lam = np.random.beta(self.alpha, self.alpha)
        # 随机生成一个索引，用于打乱图像顺序
        rand_index = np.random.permutation(len(image_batch))

        # 获取裁剪框的坐标
        bbx1, bby1, bbx2, bby2 = self.rand_bbox(image_batch[0].shape, lam)

        # 复制原始图像
        image_batch_updated = copy.deepcopy(image_batch)

        # 将随机选择的图像的裁剪区域粘贴到原始图像上
        for i in range(len(image_batch)):
            image_batch_updated[i][:, bbx1: bbx2, bby1:bby2] = image_batch[rand_index[i]][:, bbx1:bbx2, bby1:bby2]

        return image_batch_updated

    def __call__(self, image_batch):
        return self.cutmix(image_batch)
    
class Mixup:
    def __init__(self, alpha=2.0):
        self.alpha = alpha
    def mixup(self, image):
        # 获取随机数
        lam = np.random.beta(self.alpha, self.alpha)
        rand_index = np.random.permutation(len(image))
        image_copy = copy.deepcopy(image)
        # 混合图像
        mix_image = []
        for i in range(len(image)):
            mix = lam * image[i] + (1 - lam) * image_copy[rand_index[i]]
            mix_image.append(mix)
        return mix_image
    def __call__(self, image):
        return self.mixup(image)
    



