from copy import deepcopy
from configs.gym.default import default_args


walker2d_medium_expert_args = deepcopy(default_args)
walker2d_medium_expert_args["rollout_length"] = 1
walker2d_medium_expert_args["penalty_coef"] = 58
#walker2d_medium_expert_args["real_ratio"] = 0.5
walker2d_medium_expert_args["load_dynamics_path"] = "./walkerdy/"
walker2d_medium_expert_args["epoch"] = 2800