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
        self.alpha = float(alpha)
        print(f'Using CutMix, alpha is {alpha}')

    def rand_bbox(self, size, lam):
        # size: (C,H,W) or (...,H,W)
        W = size[-1]
        H = size[-2]

        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return int(bbx1), int(bby1), int(bbx2), int(bby2)

    def cutmix(self, image_batch):
        """
        image_batch: list[Tensor(C,H,W)]
        return: list[Tensor(C,H,W)] same length
        """
        if len(image_batch) <= 1:
            return image_batch

        lam = np.random.beta(self.alpha, self.alpha)
        rand_index = np.random.permutation(len(image_batch))

        bbx1, bby1, bbx2, bby2 = self.rand_bbox(image_batch[0].shape, lam)

        # clone 每个 tensor（比 deepcopy 快太多）
        out = [img.clone() for img in image_batch]

        # 注意：维度顺序是 [C, H, W] => [:, bby1:bby2, bbx1:bbx2]
        for i in range(len(out)):
            out[i][:, bby1:bby2, bbx1:bbx2] = image_batch[rand_index[i]][:, bby1:bby2, bbx1:bbx2]

        return out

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
    



