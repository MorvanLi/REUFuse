# -*- coding: utf-8 -*-
# @File    : network.py
# @Software: PyCharm

import torch
import torch.nn as nn

import B_Conv as fn
import numpy as np
from scipy.io import savemat

import torch.nn.functional as F
class FConv(nn.Module):
    def __init__(self, input_nc=3, kernel_size=3, tranNum=4):
        super(FConv, self).__init__()
        Smooth = False
        iniScale = 1.0
        inP = kernel_size
        tranNum = tranNum
        n_feats = 64
        #### FConv parameters

        self.conv1 = fn.Fconv_PCA(kernel_size, inNum=input_nc, outNum=n_feats // tranNum, tranNum=tranNum,
                                  inP=inP, padding=(kernel_size - 1) // 2, ifIni=1, Smooth=Smooth, iniScale=iniScale)
        # 第二个卷积层：不参与训练，仅用于旋转后的卷积
        self.conv2 = fn.Fconv_PCA_out(kernel_size, n_feats // tranNum, input_nc, tranNum, inP=inP,
                                      padding=(kernel_size - 1) // 2, ifIni=0, Smooth=Smooth, iniScale=iniScale)
        self.act = nn.Sequential(
            nn.ReLU(inplace=True)
        )

        for param in self.conv2.parameters():
            param.requires_grad = False
        self.eta = nn.Parameter(torch.empty(1).normal_(mean=0.1, std=0.03))

    def rotate_weights(self):
        rot_weight = torch.rot90(self.conv1.weights, 2, [-1, -2])
        rot_weight = rot_weight.transpose(0, 1)
        # print(f'rot_weight shape: {rot_weight.shape}, conv2 weights shape: {self.conv2.weights.shape}')
        assert rot_weight.shape == self.conv2.weights.shape, "Shape mismatch!"
        with torch.no_grad():
            self.conv2.weights.copy_(rot_weight.to(self.conv2.weights.device).type(self.conv2.weights.dtype))

    def forward(self, img):
        x1 = self.conv1(img)

        with torch.no_grad():
            self.rotate_weights()

        x2 = self.conv2(x1)
        x_out = self.act(x2)

        # Residual correction
        x_out_2 = img - self.eta * x_out

        return x_out_2, img, self.eta.item()


class FCNNnet(nn.Module):
    def __init__(self):
        super(FCNNnet, self).__init__()
        tranNum = 4
        Smooth = False
        iniScale = 0.1
        kernel_size = 3
        inP = kernel_size
        n_feats = 64
        act = nn.ReLU(True)
        n_resblocks = 2   ### 6

        resNet = [
            fn.ResBlock(
                fn.Fconv_PCA, n_feats // tranNum, kernel_size, tranNum=tranNum, inP=inP, act=act, Smooth=Smooth,
                iniScale=iniScale
            ) for _ in range(n_resblocks)
        ]
        self.resNet = nn.Sequential(*resNet)
    def forward(self, x_in):
        x_out = self.resNet(x_in)
        return x_out


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.HSInetL = 13  # 13  tranNum = 2
        self.conv1 = fn.Fconv_PCA(3, inNum=3, outNum=64 // 4, tranNum=4,
                                  inP=3, padding=(3 - 1) // 2, ifIni=1, Smooth=False, iniScale=0.1)
        self.B = fn.Fconv_1X1(inNum=64, outNum=3, tranNum=1, ifIni=0, bias=False, Smooth=False, iniScale=0.1)
        self.tranB = fn.Fconv_1X1(inNum=3, outNum=64, tranNum=1, ifIni=0, bias=False, Smooth=False, iniScale=0.1)
        with torch.no_grad():
            rotated_weight = torch.rot90(self.B.weights, 2, [-1, -2]).transpose(0, 1).contiguous()
            self.tranB.weights.copy_(rotated_weight)

        self.FCNNnet = FCNNnet()


    def forward(self, x):
        x_in = self.conv1(x)
        for j in range(self.HSInetL - 1):
            temp = self.B(x_in)
            tensor_numpy = abs(temp).cpu().numpy()
            tensor_numpy = np.squeeze(tensor_numpy)
            tensor_numpy = np.transpose(tensor_numpy, (1, 2, 0))
            savemat('msi.mat', {'msi': tensor_numpy})
            x_b = self.tranB(self.B(x_in) - x)
            x_in = x_in - x_b
            x_in = self.FCNNnet(x_in)
        return x_in


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        tranNum = 4
        Smooth = False
        iniScale = 0.1
        kernel_size = 3
        inP = kernel_size
        self.decoder = nn.Sequential(
            fn.Fconv_PCA_out(kernel_size, 64 // tranNum, 3, tranNum, inP=inP, padding=(3 - 1) // 2, ifIni=0,
                             Smooth=Smooth, iniScale=iniScale),
            nn.Sigmoid()
        )

    def forward(self, fm_b, fm_d):
        fm = fm_b + fm_d
        return self.decoder(fm)


class Train_Module(nn.Module):
    def __init__(self):
        super(Train_Module, self).__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x1, x2):
        x1_out = self.encoder(x1)
        x2_out = self.encoder(x2)
        out = self.decoder(x1_out, x2_out)
        return out


class FConvLayer(nn.Module):
    def __init__(self, input_nc=3, kernel_size=3, tranNum=2):
        super(FConvLayer, self).__init__()
        Smooth = False
        iniScale = 0.1
        inP = kernel_size
        tranNum = tranNum
        n_feats = 64
        #### FConv parameters

        self.conv1 = fn.Fconv_PCA(kernel_size, inNum=n_feats // tranNum, outNum=n_feats // tranNum, tranNum=tranNum,
                                  inP=inP, padding=(kernel_size - 1) // 2, ifIni=0, Smooth=Smooth, iniScale=iniScale,
                                  bias=False)
        # 第二个卷积层：不参与训练，仅用于旋转后的卷积
        self.conv2 = fn.Fconv_PCA(kernel_size, n_feats // tranNum, n_feats // tranNum, tranNum, inP=inP,
                                  padding=(kernel_size - 1) // 2, ifIni=0, Smooth=Smooth, iniScale=iniScale, bias=False)
        self.act = nn.Sequential(
            nn.ReLU(inplace=True)
        )

        for param in self.conv2.parameters():
            param.requires_grad = False

        self.eta = nn.Parameter(torch.empty(1).normal_(mean=0.1, std=0.03))
        self.theta = nn.Parameter(torch.empty(1).normal_(mean=1e-3, std=1e-4))
        self.init = fn.Fconv_PCA(kernel_size, inNum=3, outNum=n_feats // tranNum, tranNum=tranNum,
                                 inP=inP, padding=(kernel_size - 1) // 2, ifIni=1, Smooth=Smooth, iniScale=iniScale,
                                 bias=False)
        # self.init = fn.Fconv_1X1(inNum=3, outNum=64, tranNum=1, Smooth=False, bias=False, iniScale=iniScale)

    def rotate_weights(self):
        rot_weight = torch.rot90(self.conv1.weights, 2, [-1, -2])
        rot_weight = rot_weight.transpose(0, 1)
        # print(f'rot_weight shape: {rot_weight.shape}, conv2 weights shape: {self.conv2.weights.shape}')
        assert rot_weight.shape == self.conv2.weights.shape, "Shape mismatch!"
        with torch.no_grad():
            self.conv2.weights.copy_(rot_weight.to(self.conv2.weights.device).type(self.conv2.weights.dtype))

    def forward(self, x_in, img):
        ori_img = img
        x1 = self.conv1(x_in)

        with torch.no_grad():
            self.rotate_weights()

        x2 = self.conv2(x1)
        x_out = self.act(x2)

        img = self.init(img)
        # Residual correction
        x_out_2 = x_in - self.eta * (x_out - self.theta * (img - x_in))

        return x_out_2, ori_img, self.eta.item(), self.theta.item()


if __name__ == '__main__':
    model = Train_Module().cuda()
    x1 = torch.rand(1, 3, 64, 64).cuda()
    x2 = torch.rand(1, 3, 64, 64).cuda()
    print(model)
    print(model(x1, x2).shape)

