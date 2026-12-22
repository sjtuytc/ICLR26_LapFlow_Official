import sys
import os
# Add parent directory to sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, parent_dir)

from sampler.ours_sample import up
import torch
import torch.nn as nn
from scipy.stats import shapiro

torch.manual_seed(2)
eps = torch.randn((1, 3, 64, 64))

def test_down(x, ratio):
    test_down_avgpool = nn.AvgPool2d(kernel_size=ratio, stride=ratio)
    return test_down_avgpool(x)
print("p(epsilon)=",shapiro(eps.numpy())[1])
print("p(down(epsilon))=",shapiro(test_down(eps, 2).numpy())[1])
print("p(randn(down(epsilon)))=",shapiro(torch.randn_like(test_down(eps, 2)).numpy())[1])
print("p(epsilon-up(down(epsilon)))=",shapiro(eps-up(test_down(eps, 2)).numpy())[1])
print("p(down(down(epsilon)))=",shapiro(test_down(test_down(eps, 2), 2).numpy())[1])
print("p(down(epsilon)-up(down(epsilon,4)))=",shapiro(test_down(eps, 2)-up(test_down(eps,4)).numpy())[1])
