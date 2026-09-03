import numpy as np
import itertools
from typing import Literal, overload

from common.grid import RectangularGrid3D


class LocPairGenerator:
    """Base class for generators of location pairs used as channel-gain
    measurement endpoints.

    Subclasses implement `generate`, which returns a (num_pairs, 6) array
    where each row concatenates the 3D coordinates of two terminals.
    """

    def generate(self, return_locs=False):
        raise NotImplementedError


class TxRxLocPairGenerator(LocPairGenerator):
    """Generates all num_tx * num_rx pairs from independently sampled TX and RX
    locations.

    Args:
        grid: Region from which locations are sampled.
        num_tx: Number of TX locations to sample.
        num_rx: Number of RX locations to sample.
        z_val: Fixed z-coordinate for all points; if None, z is sampled from
            the grid.
    """

    def __init__(self, grid: RectangularGrid3D, num_tx, num_rx, z_val=None):
        self.grid = grid
        self.num_tx = num_tx
        self.num_rx = num_rx
        self.z_val = z_val

    @overload
    def generate(self, return_locs: Literal[False] = False) -> np.ndarray:
        ...

    @overload
    def generate(
        self, return_locs: Literal[True]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ...

    def generate(self, return_locs=False):
        """Returns a (num_tx * num_rx, 6) array of location pairs.

        Args:
            return_locs: If True, also returns the (num_tx, 3) TX and
                (num_rx, 3) RX location arrays as a tuple
                (m_loc_pairs, m_tx_locs, m_rx_locs).
        """
        m_tx_locs = self.grid.random_pts(self.num_tx, z_val=self.z_val)
        m_rx_locs = self.grid.random_pts(self.num_rx, z_val=self.z_val)
        m_loc_pairs = np.array([
            np.hstack([m_tx_locs[i], m_rx_locs[j]]) for i in range(self.num_tx)
            for j in range(self.num_rx)
        ])
        if return_locs:
            return m_loc_pairs, m_tx_locs, m_rx_locs
        return m_loc_pairs


class AllCombinationsLocPairGenerator(LocPairGenerator):
    """Generates all num_terminals*(num_terminals-1)/2 unordered pairs from a
    set of randomly sampled terminal locations.

    Args:
        grid: Region from which locations are sampled.
        num_terminals: Number of terminal locations to sample.
        z_val: Fixed z-coordinate for all points; if None, z is sampled from
            the grid.
    """

    def __init__(self, grid: RectangularGrid3D, num_terminals, z_val=None):
        self.grid = grid
        self.num_terminals = num_terminals
        self.z_val = z_val

    def generate(self, return_locs=False):
        """Returns a (num_terminals*(num_terminals-1)/2, 6) array of location
        pairs.

        Args:
            return_locs: If True, also returns the (num_terminals, 3) terminal
                location array as a tuple (m_loc_pairs, m_locs).
        """
        m_locs = self.grid.random_pts(self.num_terminals, z_val=self.z_val)
        m_loc_pairs = np.array(list(itertools.combinations(m_locs,
                                                           2))).reshape(-1, 6)
        if return_locs:
            return m_loc_pairs, m_locs
        return m_loc_pairs
