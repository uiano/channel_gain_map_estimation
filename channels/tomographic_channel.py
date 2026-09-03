import abc
from IPython.core.debugger import set_trace
import numpy as np
from datetime import datetime
import matplotlib.cm as cm
import matplotlib.pyplot as plt

from common.environment import SLField
from gsim.gfigure import GFigure

from common.fields import FunctionVectorField, VectorField
from common.utilities import natural_to_dB, dbm_to_watt, watt_to_dbm
from channels.channel import Channel

import logging

log = logging.getLogger("channel")
log.setLevel(logging.DEBUG)

speed_of_light = 3e8


class TomographicChannel(Channel):

    def __init__(
            self,
            *args,
            slf: SLField | VectorField = None,
            nesh_scaling=False,
            integral_mode='c',  # Can be 'c' or 'python'
            **kwargs):

        assert slf is not None

        super().__init__(*args, **kwargs)

        assert slf.output_length == 1
        self.slf = slf
        self.nesh_scaling = nesh_scaling
        self.integral_mode = integral_mode

    def dbabsorption(self, pt_1, pt_2):
        """Returns the attenuation due to absorption between points pt_1 and
        pt_2. """

        integral = self.slf.line_integral(pt_1, pt_2,
                                          mode=self.integral_mode)[0]

        if self.nesh_scaling:
            integral = integral / np.sqrt(np.linalg.norm(pt_2 - pt_1))

        return integral

    def _dbgain_scalar(self, pt_1, pt_2):
        """See Channel._dbgain_scalar."""
        friis = super().dbgain_free_space(pt_1, pt_2)
        absorption = self.dbabsorption(pt_1, pt_2)
        return friis - absorption

    @property
    def region_lims(self):
        return self.slf.grid.region_lims
