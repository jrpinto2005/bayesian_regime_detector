

import numpy as np

from bayesian_regime_detector.inference.backward_table import BackwardTable
from bayesian_regime_detector.inference.forward_table import ForwardTable
from bayesian_regime_detector.inference.log_space import log_sum_exp
from bayesian_regime_detector.inference.log_space import log_sum_exp
from bayesian_regime_detector.inference.posterior_table import PosteriorTable


class PosteriorDecoder:
    def decode(self, forward_table: ForwardTable, backward_table: BackwardTable) -> PosteriorTable:
        if len(forward_table) != len(backward_table):
            raise ValueError(
                "The forward and backward tables must have the same number of time steps."
            )
        log_gamma_unnormalized = forward_table.log_alpha + backward_table.log_beta
        row_log_sums = np.array([log_sum_exp(row) for row in log_gamma_unnormalized])
        gamma = np.exp(log_gamma_unnormalized - row_log_sums[:, None])
        return PosteriorTable(gamma=gamma)