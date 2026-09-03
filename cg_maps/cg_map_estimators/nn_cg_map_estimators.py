import numpy as np

from cg_maps.cg_map_estimators.cg_map_estimator import CgMapEstimator
from cg_maps.cg_map_estimators.data_structures import CgMeas
from channels.channel import Channel


class NNChannel(Channel):

    def __init__(self, cg_meas: CgMeas, num_neighbors: int):
        super().__init__()
        self.cg_meas = cg_meas
        self.num_neighbors = num_neighbors

    def _dbgain_scalar(self, pt_1, pt_2):
        """Finds the `num_neighbors` nearest neighbors to the measurement points
        in `cg_meas`. Returns the average of the gain of these neighbors as the
        estimated gain between `pt_1` and `pt_2`. """
        m_locs = self.cg_meas.m_locs  # (num_meas, 6)
        v_meas = self.cg_meas.v_meas  # (num_meas,)
        pt_12 = np.hstack([pt_1, pt_2])[None, ...]  # (1, 6)
        v_dist_1 = np.linalg.norm(m_locs - pt_12, axis=1)  # (num_meas,)
        pt_21 = np.hstack([pt_2, pt_1])[None, ...]  # (1, 6)
        v_dist_2 = np.linalg.norm(m_locs - pt_21, axis=1)  # (num_meas,)
        v_dist = np.minimum(v_dist_1, v_dist_2)  # (num_meas,)
        neighbor_idxs = np.argsort(
            v_dist)[:self.num_neighbors]  # (num_neighbors,)
        return np.mean(v_meas[neighbor_idxs])


class NNCgMapEstimator(CgMapEstimator):
    """
    This estimator produces a channel that returns the average of the gain of
    the `num_neighbors` nearest neighbors in the training data. 
    """

    def __init__(self, num_neighbors: int):
        self.num_neighbors = num_neighbors

    def estimate(self, cg_meas: CgMeas) -> NNChannel:
        return NNChannel(cg_meas, self.num_neighbors)

    @property
    def name(self):
        return f"{self.num_neighbors}-NN"
