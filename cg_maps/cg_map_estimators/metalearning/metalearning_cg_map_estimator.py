import numpy as np
import torch

from cg_maps.cg_map_estimators.cg_map_estimator import CgMapEstimator
from cg_maps.cg_map_estimators.data_structures import CgMeas
from cg_maps.cg_map_estimators.metalearning.metanetworks import Metanetwork, RawPredictor
from channels.channel import Channel


class MetalearningCgMapEstimator(CgMapEstimator):
    """ CgMapEstimator that uses a metanetwork. 
    
    This layer is concerned with the domain logic that is specific to wireless
    communications and CG map estimation.
    
    It essentially constructs a Channel object using the predictor returned by
    the metanetwork. 
    """

    class OuterPredictorChannel(Channel):

        def __init__(self, predictor: RawPredictor, **kwargs):
            super().__init__(**kwargs)
            self.predictor = predictor

        def dbgain(self, pt_1, pt_2):
            """See Channel.dbgain for the 1D / 2D input contract."""
            is_input_1D = pt_1.ndim == 1
            pt_1 = torch.from_numpy(np.atleast_2d(pt_1)).float()
            pt_2 = torch.from_numpy(np.atleast_2d(pt_2)).float()
            x = torch.hstack([pt_1, pt_2])  # (num_pts, 6)
            out = self.predictor.get_prediction(x)  # (num_pts,)
            if is_input_1D:
                return out.item()
            return out.detach().cpu().numpy()

    def __init__(self, metanetwork: Metanetwork, channel_params, **kwargs):
        super().__init__(**kwargs)
        self.metanetwork = metanetwork
        self.channel_params = channel_params

    def estimate(self, cg_meas: CgMeas):

        # This fits the network to the environment where the measurements
        # cg_meas were collected.
        outer_predictor = self.metanetwork.predict([cg_meas])[0]

        return self.OuterPredictorChannel(predictor=outer_predictor,
                                          **self.channel_params.__dict__)

    @property
    def name(self):
        if hasattr(self.metanetwork, "name"):
            return self.metanetwork.name
        else:
            return f"MetalearningCgMapEstimator"
