from scheduling_flow_matching import PyramidFlowMatchEulerDiscreteScheduler
from scheduling_residual_fm import PyramidCausalFlowMatchEulerDiscreteScheduler

# scheduler = PyramidFlowMatchEulerDiscreteScheduler()
# print('Old start', scheduler.start_sigmas)
# print('Old end', scheduler.end_sigmas)
# print('old ts', scheduler.timesteps_per_stage)

new_scheduler = PyramidCausalFlowMatchEulerDiscreteScheduler()

print('timesteps per stage', new_scheduler.timesteps_per_stage)
print('start', new_scheduler.start_timesteps)
print('New ts', [t.shape for t in new_scheduler.timesteps_per_stage])

# print('New start', new_scheduler.start_sigmas)
# print('New end', new_scheduler.end_sigmas)
# print('New ts', [t.shape for t in new_scheduler.timesteps_per_stage.values()])
# print('New Sigmas', [s.shape for s in new_scheduler.sigmas_per_stage.values()])

# print('Setting timesteps!')
# new_scheduler.set_timesteps(28, 1)
# print('Sigmas', new_scheduler.sigmas)
# print('Timesteps', new_scheduler.timesteps)