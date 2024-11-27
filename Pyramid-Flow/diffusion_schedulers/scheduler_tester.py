from scheduling_flow_matching import PyramidFlowMatchEulerDiscreteScheduler
from scheduling_residual_fm import PyramidCausalFlowMatchEulerDiscreteScheduler

scheduler = PyramidFlowMatchEulerDiscreteScheduler()
print('Old start', scheduler.start_sigmas)
print('Old end', scheduler.end_sigmas)
print('old ts', scheduler.timesteps_per_stage)

new_scheduler = PyramidCausalFlowMatchEulerDiscreteScheduler()
print('New start', new_scheduler.start_sigmas)
print('New end', new_scheduler.end_sigmas)
print('New ts', new_scheduler.timesteps_per_stage)
