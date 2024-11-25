from scheduling_flow_matching import PyramidFlowMatchEulerDiscreteScheduler
from scheduling_residual_fm import PyramidCausalFlowMatchEulerDiscreteScheduler

scheduler = PyramidFlowMatchEulerDiscreteScheduler()
print('Old start', scheduler.start_sigmas)
print('Old end', scheduler.end_sigmas)
print('Old ratios', scheduler.timestep_ratios)

new_scheduler = PyramidCausalFlowMatchEulerDiscreteScheduler()
print('New start', new_scheduler.start_sigmas)
print('New end', new_scheduler.end_sigmas)
print('New ratios', new_scheduler.timestep_ratios)
