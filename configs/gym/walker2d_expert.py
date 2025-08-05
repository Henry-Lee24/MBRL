from copy import deepcopy
from configs.gym.default import default_args


walker2d_expert_args = deepcopy(default_args)
walker2d_expert_args["rollout_length"] = 1
walker2d_expert_args["penalty_coef"] = 180
#walker2d_expert_args["real_ratio"] = 0.5