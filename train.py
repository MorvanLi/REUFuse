# -*- coding: utf-8 -*-
# @File    : train.py
# @Software: PyCharm

import os.path
import datetime
from tqdm import tqdm
import torchvision.transforms as transforms
import torch
from torch.optim import lr_scheduler, Adam
from torch.utils.data import DataLoader
import torchvision
import torch.optim as optim
import numpy as np
import random
from myutils.dataloader_custom import CustomDataset, Data, RealMFF
from PIL import Image
import argparse
from myutils.loss import LpLssimLoss
from tensorboardX import SummaryWriter
import scipy.io
from myutils.commom import mkdir, log, set_log_path
from network import Train_Module
import kornia



def training_setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def main(train_loder, args):
    device = args.device
    n_epochs = args.n_epochs
    batch_size = args.batch_size
    model_dir = args.saveModel_dir
    set_log_path('./log/')
    mkdir(model_dir)
    mkdir('./log/')

    # model
    net = Train_Module().to(device)

    Loss_ssim  = LpLssimLoss().to(device)
    MSELoss = torch.nn.MSELoss().to(device)

    # Loss_ssim = kornia.losses.MS_SSIMLoss().to(device)
    L1Loss = torch.nn.L1Loss().to(device)

    # optimize
    optimizer = optim.Adam(net.parameters(), 0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.n_steps, gamma=args.gamma)

    best_loss = 100000.0
    # train process
    running_loss = 0.
    for epoch in range(0, n_epochs):
        net.train()
        train_bar = tqdm(train_loder)
        for i, (image1, image2, label) in enumerate(train_bar):
            image1 = image1.to(device)
            image2 = image2.to(device)
            label = label.to(device)
            out = net(image1, image2)

            # Loss
            loss = 0.2 * MSELoss(label, out) + 0.8 * Loss_ssim(label, out)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            train_bar.desc = "train epoch[{}/{}] loss:{:.3f}".format(epoch + 1,
                                                                     n_epochs,
                                                                     loss)

        # 使用 log 函数记录 loss 到日志文件
        log(f"Epoch {epoch + 1}: Loss = {running_loss:.6f}")
        torch.save(net.state_dict(), model_dir + f"best_{epoch + 1}.pth")
        print(f"The best pth is: {best_loss}, at: {epoch}")
        running_loss = 0.0
        scheduler.step()

    print('-------------Congratulations! Training Done!!!-------------')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_ch", type=int, default=3, help='rgb is 3,gray is 1')
    parser.add_argument("--out_ch", type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda:1')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--n_epochs', type=int, default=100, help='number of epochs to train')
    parser.add_argument('--n_steps', type=int, default=200, help='number of epochs to update learning rate')
    parser.add_argument('--gamma', type=float, default=0.1, help='')
    parser.add_argument('--dataset_dir', type=str, default="./train_data/Real-MFF")
    parser.add_argument('--saveModel_dir', type=str, default='./model_weight/')
    return parser.parse_args()


if __name__ == '__main__':
    print("----------------------------------------")
    training_setup_seed(42)
    args = parse_args()
    transforms_ = [transforms.Resize((256, 256), Image.BICUBIC),
                   transforms.ToTensor()]
    train_set = Data(dataset_dir=args.dataset_dir)
    custom_dataloader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                   pin_memory=True, num_workers=6)
    main(custom_dataloader, args)
