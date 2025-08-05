from copy import deepcopy
from configs.neorl.default import default_args


halfcheetah_v3_low_args = deepcopy(default_args)
halfcheetah_v3_low_args["rollout_length"] = 5
halfcheetah_v3_low_args["penalty_coef"] = 0.6
#halfcheetah_v3_low_args["auto_alpha"] = False
halfcheetah_v3_low_args["real_ratio"] = 0.5