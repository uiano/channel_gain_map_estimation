import numpy as np

from cg_maps.cg_map_estimators.data_structures import CgMeas
from channels.channel import Channel


def collect_cg_meas(channel: Channel,
                    m_loc_pairs: np.ndarray,
                    noise_std=None) -> CgMeas:
    if noise_std is not None:
        raise NotImplementedError
    assert m_loc_pairs.shape[1] == 6
    v_meas = np.array([
        channel.dbgain(m_loc_pairs[i, 0:3], m_loc_pairs[i, 3:6])
        for i in range(m_loc_pairs.shape[0])
    ])
    return CgMeas(m_locs=m_loc_pairs, v_meas=v_meas)
