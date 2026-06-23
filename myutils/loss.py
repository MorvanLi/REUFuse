# -*- coding: utf-8 -*-
# @File    : loss.py
# @Software: PyCharm
from math import exp
import torch.nn.functional as F
import torch.nn as nn
import torch


class LpLssimLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True):
        """
            Constructor
        """
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self.create_window(window_size, self.channel)

    def gaussian(self, window_size, sigma):
        """
            Get the gaussian kernel which will be used in SSIM computation
        """
        gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        """
            Create the gaussian window
        """
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)  # [window_size, 1]
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)  # [1,1,window_size, window_size]
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def _ssim(self, img1, img2, window, window_size, channel, size_average=True):
        """
            Compute the SSIM for the given two image
            The original source is here: https://stackoverflow.com/questions/39051451/ssim-ms-ssim-for-tensorflow
        """
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)

    # def image_gradient(self, input, gray=False):
    #     #     input_device = input.device
    #     #     base_kernel = torch.tensor([[-1, -1, -1],
    #     #                                 [-1, 8, -1],
    #     #                                 [-1, -1, -1]], dtype=torch.float32).to(input_device)
    #     #     # base_kernel = torch.tensor([[0,  1,  0],
    #     #     #                             [1, -4,  1],
    #     #     #                             [0,  1,  0]], dtype=torch.float32).to(device)
    #     #     if gray:
    #     #         conv_op = nn.Conv2d(1, 1, kernel_size=3, bias=False, padding=1).to(input_device)
    #     #
    #     #         kernel = base_kernel.reshape((1, 1, 3, 3))
    #     #         conv_op.weight.data = kernel
    #     #         return conv_op(input)
    #     #     else:
    #     #         conv_op = nn.Conv2d(3, 1, kernel_size=3, bias=False, padding=1).to(input_device)
    #     #
    #     #         kernel = torch.zeros((1, 3, 3, 3), dtype=torch.float32).to(input_device)
    #     #         for i in range(3):
    #     #             kernel[:, i] = base_kernel
    #     #         conv_op.weight.data = kernel
    #     #         return conv_op(input)

    def forward(self, image_in, image_out):

        # Check if need to create the gaussian window
        (_, channel, _, _) = image_in.size()
        if channel == self.channel and self.window.data.type() == image_in.data.type():
            pass
        else:
            window = self.create_window(self.window_size, channel)
            window = window.to(image_out.get_device())
            window = window.type_as(image_in)
            self.window = window
            self.channel = channel

        # Lp
        # Lp = torch.sqrt(torch.sum(torch.pow((image_in - image_out), 2)))/3  # 二范数
        # # Lp = torch.sum(torch.abs(image_in - image_out))  # 一范数
        # Lssim
        Lssim = 1 - self._ssim(image_in, image_out, self.window, self.window_size, self.channel, self.size_average)
        return Lssim
