from copy import deepcopy
from configs.gym.default import default_args


halfcheetah_expert_args = deepcopy(default_args)
halfcheetah_expert_args["rollout_length"] = 5
halfcheetah_expert_args["penalty_coef"] = 120
halfcheetah_expert_args["real_ratio"] = 0.5