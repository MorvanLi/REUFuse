# -*- coding: utf-8 -*-
# @File    : dataloader_custom.py
# @Software: PyCharm


from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import os
import random
import cv2
import numpy as np
import torch

class CustomDataset(Dataset):
    def __init__(self, dataset_dir, transforms_,  rgb=True):
        self.dataset_dir = dataset_dir
        self.file_list = os.listdir(self.dataset_dir)
        self.transform = transforms.Compose(transforms_)
        self.rgb = rgb

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, item):
        temp_dir = os.listdir(os.path.join(self.dataset_dir, self.file_list[item]))
        temp_idx = random.randint(0, 3)
        chird_dir = temp_dir[temp_idx]
        if self.rgb == True:
            img1 = Image.open(
                self.dataset_dir + '/' + self.file_list[item] + "/" + chird_dir + "/" + self.file_list[item] + "_1.jpg")
            img2 = Image.open(
                self.dataset_dir + '/' + self.file_list[item] + "/" + chird_dir + "/" + self.file_list[item] + "_2.jpg")
            label = Image.open(self.dataset_dir + '/' + self.file_list[item] + "/" + chird_dir + "/" + self.file_list[
                item] + "_ground.jpg")
        else:
            img1 = Image.open(self.dataset_dir + '/' + self.file_list[item] + "/" + chird_dir + "/" + self.file_list[
                item] + "_1.jpg").convert('L')
            img2 = Image.open(self.dataset_dir + '/' + self.file_list[item] + "/" + chird_dir + "/" + self.file_list[
                item] + "_2.jpg").convert('L')
            label = Image.open(self.dataset_dir + '/' + self.file_list[item] + "/" + chird_dir + "/" + self.file_list[
                item] + "_ground.jpg").convert('L')
        # 裁剪为256*256
        img1 = img1.resize((256, 256), Image.BICUBIC)
        img2 = img2.resize((256, 256), Image.BICUBIC)
        label = label.resize((256, 256), Image.BICUBIC)
        # 水平翻转
        if random.random() < 0.5:
            img1 = img1.transpose(Image.FLIP_LEFT_RIGHT)
            img2 = img2.transpose(Image.FLIP_LEFT_RIGHT)
            label = label.transpose(Image.FLIP_LEFT_RIGHT)
        img1 = self.transform(img1)
        img2 = self.transform(img2)
        label = self.transform(label)
        return img1, img2, label



def image_read_cv2(path, mode='RGB'):
    img_BGR = cv2.imread(path).astype('float32')
    assert mode == 'RGB' or mode == 'GRAY' or mode == 'YCrCb', 'mode error'
    if mode == 'RGB':
        img = cv2.cvtColor(img_BGR, cv2.COLOR_BGR2RGB)
    elif mode == 'GRAY':
        img = np.round(cv2.cvtColor(img_BGR, cv2.COLOR_BGR2GRAY))
    elif mode == 'YCrCb':
        img = cv2.cvtColor(img_BGR, cv2.COLOR_BGR2YCrCb)
    return img
class DataTest(Dataset):
    def __init__(self, testData_dir, transforms_):
        self.testData_dir = testData_dir
        self.file_list = os.listdir(os.path.join(testData_dir, "far"))
        self.file_list = sorted(self.file_list)
        self.transform = transforms_

    def __getitem__(self, idx):

        path1 = self.testData_dir + "/" + "far/" + f"{idx + 1}.jpg"
        path2 = self.testData_dir + "/" + "near/" + f"{idx + 1}.jpg"

        if os.path.isfile(path1):
            image1 = image_read_cv2(self.testData_dir + "/" + "far/" + f"{idx + 1}.jpg", mode="RGB")/255.0
            image2 = image_read_cv2(self.testData_dir + "/" + "near/" + f"{idx + 1}.jpg", mode="RGB")/255.0
        else:
            image1 = image_read_cv2(self.testData_dir + "/" + "far/" + f"{idx + 1}.png", mode="RGB")/255.0
            image2 = image_read_cv2(self.testData_dir + "/" + "near/" + f"{idx + 1}.png", mode="RGB")/255.0

        # if image1.mode != "RGB":
        #     img1 = image1.convert("RGB")
        #     img2 = image2.convert("RGB")
        # else:
        #     img1 = image1
        #     img2 = image2
        # img1 = self.transform(img1)
        # img2 = self.transform(img2)
        return image1, image2

    def __len__(self):
        return len(self.file_list)



class Normalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image1, image2, gt, body=None, detail=None):
        image1 = (image1 - self.mean) / self.std
        image2 = (image2 - self.mean) / self.std
        gt = gt
        return image1, image2, gt

class RandomCrop(object):
    def __call__(self, near, far, gt, detail=None):
        H,W,_   = near.shape
        randw   = np.random.randint(W/8)
        randh   = np.random.randint(H/8)
        offseth = 0 if randh == 0 else np.random.randint(randh)
        offsetw = 0 if randw == 0 else np.random.randint(randw)
        p0, p1, p2, p3 = offseth, H+offseth-randh, offsetw, W+offsetw-randw

        return near[p0:p1,p2:p3, :], far[p0:p1,p2:p3], gt[p0:p1,p2:p3]

class RandomFlip(object):
    def __call__(self, image, mask=None, body=None, detail=None):
        if np.random.randint(2)==0:
            if mask is None:
                return image[:,::-1,:].copy()
            return image[:,::-1,:].copy(), mask[:, ::-1].copy(), body[:, ::-1].copy()
        else:
            if mask is None:
                return image
            return image, mask, body

class Resize(object):
    def __init__(self, H, W):
        self.H = H
        self.W = W

    def __call__(self, image, mask, body, detail=None):
        image = cv2.resize(image, dsize=(self.W, self.H), interpolation=cv2.INTER_LINEAR)
        mask  = cv2.resize(mask, dsize=(self.W, self.H), interpolation=cv2.INTER_LINEAR)
        body  = cv2.resize(body, dsize=(self.W, self.H), interpolation=cv2.INTER_LINEAR)
        # detail= cv2.resize( detail, dsize=(self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return image, mask, body

class ToTensor(object):
    def __call__(self, image1, image2, label, body=None, detail=None):
        image1 = torch.from_numpy(image1)
        image1 = image1.permute(2, 0, 1)

        image2 = torch.from_numpy(image2)
        image2 = image2.permute(2, 0, 1)

        label = torch.from_numpy(label)
        label = label.permute(2, 0, 1)
        return image1, image2, label


class Data(Dataset):
    def __init__(self,dataset_dir):
        self.normalize = Normalize(mean=np.array([[[124.55, 118.90, 102.94]]]), std=np.array([[[ 56.77,  55.97,  57.50]]]))
        self.randomcrop = RandomCrop()
        self.randomflip = RandomFlip()
        self.resize = Resize(256, 256)
        self.totensor = ToTensor()
        self.dataset_dir = dataset_dir
        self.file_list = os.listdir(self.dataset_dir)

    def __getitem__(self, idx):
        temp_dir = os.listdir(os.path.join(self.dataset_dir, self.file_list[idx]))
        temp_idx = random.randint(0, 3)
        chird_dir = temp_dir[temp_idx]

        image1 = cv2.imread(self.dataset_dir + '/' + self.file_list[idx] + "/" + chird_dir + "/" + self.file_list[idx] + "_1.jpg").astype(np.float32)/255.
        image2 = cv2.imread(self.dataset_dir + '/' + self.file_list[idx] + "/" + chird_dir + "/" + self.file_list[idx] + "_2.jpg").astype(np.float32)/255.
        label = cv2.imread(self.dataset_dir + '/' + self.file_list[idx] + "/" + chird_dir + "/" + self.file_list[idx] + "_ground.jpg").astype(np.float32)/255.
        # near, far, gt = self.normalize(image1, image2, label)
        # near = near.astype(np.float32)
        # far = far.astype(np.float32)
        near, far, gt = self.randomcrop(image1, image2, label)
        near, far, gt = self.randomflip(near, far, gt)
        near, far, gt = self.resize(near, far, gt)
        near, far, gt = self.totensor(near, far, gt)


        return near, far, gt

    def __len__(self):
        return len(self.file_list)

    def collate(self, batch):
        image1, image2, label = [list(item) for item in zip(*batch)]
        image1 = torch.from_numpy(np.stack(image1, axis=0))
        image2 = torch.from_numpy(np.stack(image2, axis=0))
        label = torch.from_numpy(np.stack(label, axis=0))
        return image1, image2, label



class RealMFF(Dataset):
    def __init__(self, dataset_dir):
        self.normalize = Normalize(mean=np.array([[[124.55, 118.90, 102.94]]]), std=np.array([[[56.77, 55.97, 57.50]]]))
        self.randomcrop = RandomCrop()
        self.randomflip = RandomFlip()
        self.resize = Resize(256, 256)
        self.totensor = ToTensor()
        self.dataset_dir = dataset_dir
        self.file_list = sorted(os.listdir(self.dataset_dir))

    def __getitem__(self, idx):
        # temp_dir = os.listdir(os.path.join(self.dataset_dir, self.file_list[idx]))
        # temp_idx = random.randint(0, 3)
        # chird_dir = temp_dir[temp_idx]

        image1 = cv2.imread(self.dataset_dir + "/" + self.file_list[idx] + "/" + self.file_list[
            idx] + "_A.png").astype(np.float32) / 255.
        image2 = cv2.imread(self.dataset_dir + "/" + self.file_list[idx] + "/" + self.file_list[
            idx] + "_B.png").astype(np.float32) / 255.
        label = cv2.imread(self.dataset_dir + "/" + self.file_list[idx] + "/" + self.file_list[
            idx] + "_F.png").astype(np.float32) / 255.
        # near, far, gt = self.normalize(image1, image2, label)
        # near = near.astype(np.float32)
        # far = far.astype(np.float32)
        near, far, gt = self.randomcrop(image1, image2, label)
        near, far, gt = self.randomflip(near, far, gt)
        near, far, gt = self.resize(near, far, gt)
        near, far, gt = self.totensor(near, far, gt)

        return near, far, gt

    def __len__(self):
        return len(self.file_list)

    def collate(self, batch):
        image1, image2, label = [list(item) for item in zip(*batch)]
        image1 = torch.from_numpy(np.stack(image1, axis=0))
        image2 = torch.from_numpy(np.stack(image2, axis=0))
        label = torch.from_numpy(np.stack(label, axis=0))
        return image1, image2, label