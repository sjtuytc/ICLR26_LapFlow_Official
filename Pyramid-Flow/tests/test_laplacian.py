import unittest

import torch
from torch.nn.functional import interpolate

class LaplacianTransformTest(unittest.TestCase):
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

unittest.main()