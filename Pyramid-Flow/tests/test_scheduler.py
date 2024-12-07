import unittest
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

import torch
from diffusion_schedulers.scheduling_residual_fm import PyramidCausalFlowMatchEulerDiscreteScheduler

class CausalSchedulerTest(unittest.TestCase):
    def testTimestepsPerStage(self):
        scheduler = PyramidCausalFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000,
                                                                 stages=3,
                                                                 stage_range=[0, 1/3, 2/3, 1])
        
        t = scheduler.timesteps_per_stage
        assert torch.allclose(t[0], torch.linspace(0, 1, 1000))
        assert torch.allclose(t[1], torch.linspace(1/3, 1, 667))
        assert torch.allclose(t[2], torch.linspace(2/3, 1, 334))

unittest.main()