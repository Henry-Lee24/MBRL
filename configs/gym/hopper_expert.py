from copy import deepcopy
from configs.gym.default import default_args


hopper_expert_args = deepcopy(default_args)
hopper_expert_args["rollout_length"] = 5
hopper_expert_args["penalty_coef"] = 160
hopper_expert_args["real_ratio"] = 0.5