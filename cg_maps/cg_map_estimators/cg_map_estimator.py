from cg_maps.cg_map_estimators.data_structures import CgMeas
from channels.channel import Channel


class CgMapEstimator():

    def estimate(self, cg_meas: CgMeas) -> Channel:
        raise NotImplementedError

    def train(self, cg_meas: list[CgMeas]):
        raise NotImplementedError
