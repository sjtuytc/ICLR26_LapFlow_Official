import unittest
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

import torch
from tqdm import trange
import random

def down(x, scale):
    return torch.nn.functional.interpolate(x, size=(x.shape[-2] // scale, x.shape[-1] // scale), mode='bilinear')

def up(x, scale):
    return torch.nn.functional.interpolate(x, size=(x.shape[-2] * scale, x.shape[-1] * scale), mode='nearest')

class LaplacianTransformTest(unittest.TestCase):
    def testInterpolationPool(self):
        test_rounds = 100
        resolutions = [8, 16, 32]
        for _ in trange(test_rounds):
            x = torch.rand((1,1, resolutions[-1], resolutions[-1]), dtype=torch.float64)# For float32 a tolerance increase is required for allclose!
            avg_pool_operator = torch.nn.AvgPool2d(kernel_size=2, stride=2)
            avg_pool_result = avg_pool_operator(x)
            down_result = down(x, scale=2)
            assert torch.allclose(avg_pool_result, down_result)

    def testInterpolationUpsample(self):
        test_rounds = 100
        resolutions = [8, 16, 32]
        for _ in trange(test_rounds):
            x = torch.rand((1,1, resolutions[-1], resolutions[-1]), dtype=torch.float64)# For float32 a tolerance increase is required for allclose!
            upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
            upsample_res = upsample(x)
            up_result = up(x, scale=2)
            assert torch.allclose(upsample_res, up_result)

    def testDownsaple(self):
        x = torch.tensor([[0, 1], [2, 3]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)# 2, 2
        y_expected = torch.tensor([[1.5]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)# Expected averaging
        y_actual = torch.nn.functional.interpolate(x, size=(1, 1), mode='bilinear')# 2, 2 -> 1, 1
        assert torch.allclose(y_expected, y_actual)

        x = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)# 2, 4
        y_expected = torch.tensor([[2.5, 4.5]]).unsqueeze(0).unsqueeze(0)# Expected averaging
        y_actual = torch.nn.functional.interpolate(x, size=(1, 2), mode='bilinear')# 2, 4 -> 1, 2
        assert torch.allclose(y_expected, y_actual)

    def testUpsample(self):
        x = torch.tensor([[0, 1], [2, 3]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)# 2, 2
        y_expected = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)# Expecting Copying
        y_actual = torch.nn.functional.interpolate(x, size=(4, 4), mode='nearest')# 2, 2 -> 4, 4

        assert torch.allclose(y_expected, y_actual)

    def testLaplacianConsistency(self):
        test_rounds = 100
        max_resolutions = [32, 64, 128]
        scales = [2, 4]

        for _ in trange(test_rounds):
            h = random.choice(max_resolutions)
            w = h
            scale = random.choice(scales)
            x = torch.rand((1,1, h, w), dtype=torch.float64)# For float32 a tolerance increase is required for allclose!

            x_3 = down(down(x, scale), scale)
            x_2 = down(x, scale) - up(x_3, scale)
            x_1 = x - up(down(x, scale), scale)

            reconstructed = x_1 + up(x_2, scale) + up(up(x_3, scale), scale)

            assert torch.allclose(reconstructed, x)

    def testUpsample2(self):
        test_rounds = 100
        resolutions = [2, 4, 8, 16, 32]
        scales = [2, 4, 8]
        for _ in trange(test_rounds):
            h = random.choice(resolutions)
            w = h
            scale = random.choice(scales)
            x = torch.rand((1,1, h, w))

            upsample_gt = self.upsampleImplNaive(x, scale)
            upsample_torch = up(x, scale)
            assert torch.allclose(upsample_gt, upsample_torch)


    def upsampleImplNaive(self, x, factor):
        h, w = x.shape[-2], x.shape[-1]
        newh, neww = h * factor, w * factor
        upsampled = torch.zeros((1,1, newh, neww))
        for i in range(h):
            for j in range(w):
                for fx in range(factor):
                    for fy in range(factor):
                        upsampled[0][0][i * factor + fx][j * factor + fy] = x[0][0][i][j]
        return upsampled

unittest.main()