import numpy as np

import torch

_TERMINAL_LOC_TOL = 1e-3


def _round_locs(m_locs_3, tol=_TERMINAL_LOC_TOL):
    """Round 3D locations to a grid of step `tol` so that near-duplicate
    floating-point coordinates collapse to the same key."""
    return np.round(np.asarray(m_locs_3) / tol) * tol


def _unique_terminal_locs(m_locs, tol=_TERMINAL_LOC_TOL):
    """Unique 3D terminal locations appearing as either endpoint of a
    measurement, after rounding to step `tol`. Returns shape (N, 3)."""
    m_endpoints = m_locs.reshape(-1, 3)
    return np.unique(_round_locs(m_endpoints, tol=tol), axis=0)


def _filter_rows_by_terminal_locs(m_locs,
                                  m_terminal_locs,
                                  tol=_TERMINAL_LOC_TOL):
    """Boolean mask selecting rows of `m_locs` (num_meas, 6) whose two
    endpoints both belong to `m_terminal_locs` (within `tol`)."""
    m_allowed = _round_locs(m_terminal_locs, tol=tol)
    s_allowed = {tuple(row) for row in m_allowed}
    m_pt1 = _round_locs(m_locs[:, :3], tol=tol)
    m_pt2 = _round_locs(m_locs[:, 3:], tol=tol)
    return np.array([(tuple(p1) in s_allowed) and (tuple(p2) in s_allowed)
                     for p1, p2 in zip(m_pt1, m_pt2)],
                    dtype=bool)


class CgMeas():

    def __init__(self, m_locs, v_meas):
        """
        Args:

        `m_locs`: num_meas x 6, where the first 3 columns are the 3D locations
        of the first point in the link and the last 3 columns are the 3D locations
        of the second point in the link.

        `v_meas`: num_meas vector, where each entry is the measurement of the
        channel gain for the corresponding row in `m_locs`.
        
        """

        self.m_locs = m_locs
        self.v_meas = v_meas

    @property
    def num_meas(self):
        return self.m_locs.shape[0]

    @property
    def m_terminal_locs(self):
        """Unique 3D terminal locations appearing as either endpoint of a
        measurement. Shape (N, 3)."""
        return _unique_terminal_locs(self.m_locs)

    @property
    def num_terminal_locs(self):
        return self.m_terminal_locs.shape[0]

    def filter_by_terminal_locs(self, m_terminal_locs, tol=_TERMINAL_LOC_TOL):
        """Returns a new CgMeas containing only those measurements whose two
        endpoints both belong to `m_terminal_locs` (matched up to `tol`).
        """
        v_keep = _filter_rows_by_terminal_locs(self.m_locs,
                                               m_terminal_locs,
                                               tol=tol)
        return CgMeas(m_locs=self.m_locs[v_keep], v_meas=self.v_meas[v_keep])

    def subsample_terminals(self, num_terminals):
        """Selects `num_terminals` distinct terminal locations uniformly at
        random (without replacement) and returns a new CgMeas containing only
        the measurements whose two endpoints are both in the selected set.
        """
        m_terminal_locs = self.m_terminal_locs
        num_avail = m_terminal_locs.shape[0]
        if num_terminals > num_avail:
            raise ValueError(
                f"num_terminals={num_terminals} exceeds the number of unique "
                f"terminal locations available ({num_avail}).")
        v_idx = np.random.permutation(num_avail)[:num_terminals]
        return self.filter_by_terminal_locs(m_terminal_locs[v_idx])

    @staticmethod
    def concat(l_cg_meas):
        """Concatenates a list of CgMeas objects into a single CgMeas. The
        rows of `m_locs` and entries of `v_meas` are stacked in the order of
        the input list."""
        if not l_cg_meas:
            raise ValueError("concat() received an empty list.")
        m_locs = np.concatenate([c.m_locs for c in l_cg_meas], axis=0)
        v_meas = np.concatenate([c.v_meas for c in l_cg_meas], axis=0)
        return CgMeas(m_locs=m_locs, v_meas=v_meas)

    def __repr__(self):
        return f"{self.__class__.__name__}(num_meas={self.num_meas})"

    @staticmethod
    def subsample(cg_meas, num_meas):
        """ Subsample a CgMeas object to a given number of measurements.
            
            Args:
                cg_meas: CgMeas object containing the measurements and locations.
                num_meas: Number of measurements to subsample to.
            Returns:
                A CgMeas object with the subsampled measurements and locations.
            """
        total_meas = cg_meas.v_meas.shape[0]
        assert num_meas < total_meas, "num_meas must be less than total_meas"
        indices = np.random.permutation(total_meas)
        selected_indices = indices[:num_meas]

        cg_meas_subsampled = CgMeas(m_locs=cg_meas.m_locs[selected_indices],
                                    v_meas=cg_meas.v_meas[selected_indices])
        return cg_meas_subsampled

    @staticmethod
    def remove_negligible_meas(cg_meas):
        """ Remove the negligible measurements (with -inf entries) from the CgMeas object"""

        v_valid_mask = cg_meas.v_meas != -np.inf
        return CgMeas(m_locs=cg_meas.m_locs[v_valid_mask],
                      v_meas=cg_meas.v_meas[v_valid_mask])

    def split(self, train_split, max_test_split: int | None = None):
        """Splits measurements into a training and a testing CgMeas.

        Args:
            train_split: int in [1, num_meas] or float in [0.0, 1.0].
                If int, specifies the number of training measurements.
                If float, specifies the fraction of measurements used for training.
            max_test_split: optional cap on the number of test measurements.
                Excess test measurements are dropped (not reassigned to train),
                so `train_split` keeps its original meaning across values of
                `max_test_split`.

        Returns:
            (train_cg_meas, test_cg_meas): tuple of two CgMeas objects.
        """
        num_meas = self.num_meas
        if isinstance(train_split, float) and 0.0 <= train_split <= 1.0:
            num_train = int(train_split * num_meas)
        elif isinstance(train_split, int) and 1 <= train_split <= num_meas:
            num_train = train_split
        else:
            raise ValueError(
                "train_split must be a float in [0.0, 1.0] or an int in [1, num_meas]."
            )
        v_indices = np.random.permutation(num_meas)
        train_idx = v_indices[:num_train]
        test_idx = v_indices[num_train:]
        if max_test_split is not None:
            test_idx = test_idx[:max_test_split]
        return (CgMeas(m_locs=self.m_locs[train_idx],
                       v_meas=self.v_meas[train_idx]),
                CgMeas(m_locs=self.m_locs[test_idx],
                       v_meas=self.v_meas[test_idx]))

    def get_unique_locs_and_pairwise_meas_matrix(self):
        """ Get unique locations (N, 3) and pairwise measurement matrix (N, N)
            from the CgMeas object.
        Args:
            self
        Returns:
            m_unique_locs : (N, 3) array containing the unique terminal
            locations.
            
            m_meas : (N, N) array containing the pairwise measurement between
            the unique terminal locations. The entry [i,j] will be -inf if i==j
            and np.nan if there is no measurement between the two locations
            m_unique_locs[i] and m_unique_locs[j]. 
            
            m_meas[i, j] is the measurement between m_locs_unique[i] and
            m_locs_unique[j].
                        
        """
        m_locs = self.m_locs
        v_meas = self.v_meas
        # Find unique locations
        tol = 1e-3
        m_locs_round = np.round((m_locs.reshape(-1, 3) / tol)) * tol
        """ v_inverse_ind: indices to reconstruct the original m_locs_round from the 
        unique locations. m_locs_round = m_locs_unique[v_inverse_ind] """
        m_unique_locs, v_inverse_ind = np.unique(m_locs_round,
                                                 axis=0,
                                                 return_inverse=True)

        m_meas = np.full((m_unique_locs.shape[0], m_unique_locs.shape[0]),
                         np.nan)

        v_inverse_ind_1 = v_inverse_ind[0::2]  # first location in the pair
        v_inverse_ind_2 = v_inverse_ind[1::2]  # second location in the pair

        # Iterate over all measurements and fill the matrix
        for i in range(m_locs.shape[0]):
            m_meas[v_inverse_ind_1[i], v_inverse_ind_2[i]] = v_meas[i]
            m_meas[v_inverse_ind_2[i], v_inverse_ind_1[i]] = v_meas[i]

        # fill the diagonal with -inf (invalid entries) and check if there are any np.nan
        np.fill_diagonal(m_meas, -np.inf)
        if np.isnan(m_meas).any():
            print(
                "Warning: There are some np.nan entries in the pairwise measurement matrix."
            )

        return m_unique_locs, m_meas

    @staticmethod
    def get_unique_locs_pairs_and_meas_from_meas_matrix(m_unique_locs, m_meas):
        """ Get the unique measurement pairs from the unique locations and measurements matrix.
        Args:
            m_unique_locs: A (N, 3) array containing terminal locations.
            m_meas : (N, N array containing the pairwise measurement between the unique terminal locations.
                - m_meas[i, j] is the measurement between m_locs_unique[i] and m_locs_unique[j].
            
        Returns:
            m_locs_unique_pairs: (M, 6) array containing the unique pairs of terminal locations.
            v_unique_meas : (M, ) array containing the channel gain values corresponding to the pairs of terminal locations in m_locs_unique_pairs.
            Here, M = N*(N-1)/2 is the number of unique pairs.
        """

        # Get the upper triangular part of the matrix
        triu_indices = np.triu_indices(m_meas.shape[0], k=1)
        v_unique_meas = m_meas[triu_indices]
        m_locs_unique_pairs = np.concatenate(
            (m_unique_locs[triu_indices[0]], m_unique_locs[triu_indices[1]]),
            axis=1)
        return m_locs_unique_pairs, v_unique_meas


class CgMeasCapacity():
    """Contains two properties:
    
    `v_capacity`: A vector of channel-capacity values (one per pairwise link), with a
    distinct attribute name (`v_capacity`) from `CgMeas.v_meas` so that the
    units cannot be confused at call sites.

    `m_locs` has the same (num_meas, 6) layout as in `CgMeas`.
    """

    def __init__(self, m_locs, v_capacity):
        self.m_locs = m_locs
        self.v_capacity = v_capacity

    @classmethod
    def from_cg_meas(cls, cg_meas, f_gain_to_capacity):
        """Build a CgMeasCapacity from a `CgMeas` (whose `v_meas` is in dB
        gain) and a callable that maps dB gain to capacity."""
        v_capacity = np.asarray(f_gain_to_capacity(np.asarray(cg_meas.v_meas)))
        return cls(m_locs=cg_meas.m_locs, v_capacity=v_capacity)

    @property
    def num_meas(self):
        return self.m_locs.shape[0]

    @property
    def m_terminal_locs(self):
        return _unique_terminal_locs(self.m_locs)

    @property
    def num_terminal_locs(self):
        return self.m_terminal_locs.shape[0]

    def __repr__(self):
        return f"{self.__class__.__name__}(num_meas={self.num_meas})"
