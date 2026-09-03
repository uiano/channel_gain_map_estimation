import numpy as np

import torch


class AugCgMeas():

    @staticmethod
    def _as_float_tensor(arr: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            return arr.float()
        if isinstance(arr, np.ndarray):
            return torch.from_numpy(arr).float()
        raise TypeError(f"Unsupported type for AugCgMeas field: {type(arr)}")

    @staticmethod
    def _as_float_tensor_or_none(
            arr: np.ndarray | torch.Tensor | None) -> torch.Tensor | None:
        if arr is None:
            return None
        return AugCgMeas._as_float_tensor(arr)

    def __init__(self,
                 m_locs: np.ndarray | torch.Tensor,
                 v_meas: np.ndarray | torch.Tensor | None = None,
                 t_smoothed_locs: np.ndarray | torch.Tensor | None = None,
                 t_weights: np.ndarray | torch.Tensor | None = None):
        """
            All arguments are None or arrays whose first dimension is num_meas.         
        """
        self.m_locs = self._as_float_tensor(m_locs)
        self.v_meas = self._as_float_tensor_or_none(v_meas)
        self.t_smoothed_locs = self._as_float_tensor_or_none(t_smoothed_locs)
        self.t_weights = self._as_float_tensor_or_none(t_weights)

    def split(self,
              train_split: int | float,
              max_test_split: int | None = None):
        """
        Returns a tuple of two objects of class AugCgMeas. Each one is obtained
        by splitting the measurements in `self` into a training and a testing split.

        Args:
            train_split: int or float controlling the size of the training split.
            max_test_split: optional cap on the number of test measurements.
                Excess test measurements are dropped (not reassigned to train),
                so `train_split` keeps its original meaning across values of
                `max_test_split`.
        """

        # Split the measurements in train and test splits
        assert self.v_meas is not None, "v_meas must be provided to split the data."
        num_meas = self.v_meas.shape[0]
        if isinstance(train_split, float) and 0. <= train_split <= 1.0:
            num_train_meas = int(train_split * num_meas)
        elif isinstance(train_split, int) and 1 <= train_split < num_meas:
            num_train_meas = train_split
        else:
            raise ValueError(
                "train_split must be a float in [0, 1] or an int in [1, num_meas-1]"
            )
        num_test_meas = num_meas - num_train_meas
        if max_test_split is not None:
            num_test_meas = min(num_test_meas, max_test_split)

        v_indices = np.random.permutation(num_meas)
        v_test_indices = v_indices[:num_test_meas]
        # Train indices are always the last num_train_meas of the permutation,
        # so capping num_test_meas drops samples from the middle rather than
        # changing which examples land in the train split.
        v_train_indices = v_indices[-num_train_meas:]

        def _slice(attr, v_indices: np.ndarray | None) -> torch.Tensor | None:
            if attr is None:
                return None
            if hasattr(attr, "shape"):
                return attr[v_indices]
            raise ValueError()
            # elif isinstance(attr, (list, tuple)):
            #     return [attr[i] for i in v_indices]
            # else:
            #     return attr[v_indices]

        # Split the common attributes
        m_locs_train = _slice(self.m_locs, v_train_indices)
        v_meas_train = _slice(self.v_meas, v_train_indices)
        t_smoothed_locs_train = _slice(self.t_smoothed_locs, v_train_indices)
        t_weights_train = _slice(self.t_weights, v_train_indices)

        m_locs_test = _slice(self.m_locs, v_test_indices)
        v_meas_test = _slice(self.v_meas, v_test_indices)
        t_smoothed_locs_test = _slice(self.t_smoothed_locs, v_test_indices)
        t_weights_test = _slice(self.t_weights, v_test_indices)

        assert m_locs_train is not None and m_locs_test is not None

        train_obj = AugCgMeas(m_locs=m_locs_train,
                              v_meas=v_meas_train,
                              t_smoothed_locs=t_smoothed_locs_train,
                              t_weights=t_weights_train)
        test_obj = AugCgMeas(m_locs=m_locs_test,
                             v_meas=v_meas_test,
                             t_smoothed_locs=t_smoothed_locs_test,
                             t_weights=t_weights_test)

        return train_obj, test_obj

    def get_features_and_targets(self):
        """
        Returns a tuple of AugCgMeas objects. The first one contains the
        features (m_locs, t_smoothed_locs, t_weights) of `self` and the second
        one contains the targets (v_meas) of `self`. 
        """
        features = AugCgMeas(m_locs=self.m_locs,
                             v_meas=None,
                             t_smoothed_locs=self.t_smoothed_locs,
                             t_weights=self.t_weights)
        targets = AugCgMeas(m_locs=self.m_locs,
                            v_meas=self.v_meas,
                            t_smoothed_locs=None,
                            t_weights=None)
        return features, targets

    def __getitem__(self, ind):
        """
        Returns an AugCgMeas containing the measurement(s) selected by `ind`.

        `ind` may be a Python int (scalar — preserved as a length-1 slice for
        back-compat), a `slice`, or any tensor-compatible index (list, ndarray,
        LongTensor, BoolTensor).
        """
        if isinstance(ind, int):
            ind = slice(ind, ind + 1)

        def _select(attr):
            return attr[ind] if attr is not None else None

        return AugCgMeas(m_locs=self.m_locs[ind],
                         v_meas=_select(self.v_meas),
                         t_smoothed_locs=_select(self.t_smoothed_locs),
                         t_weights=_select(self.t_weights))

    @staticmethod
    def concat(l_aug_cg_meas: list["AugCgMeas"]) -> "AugCgMeas":
        """
        Concatenates a list of AugCgMeas objects into a single AugCgMeas object. 
        """

        m_locs = torch.cat([obj.m_locs for obj in l_aug_cg_meas], dim=0)

        l_meas = [
            obj.v_meas for obj in l_aug_cg_meas if obj.v_meas is not None
        ]
        v_meas = torch.cat(l_meas, dim=0) if l_meas else None

        l_smoothed_locs = [
            obj.t_smoothed_locs for obj in l_aug_cg_meas
            if obj.t_smoothed_locs is not None
        ]
        t_smoothed_locs = torch.cat(l_smoothed_locs,
                                    dim=0) if l_smoothed_locs else None

        l_weights = [
            obj.t_weights for obj in l_aug_cg_meas if obj.t_weights is not None
        ]
        t_weights = torch.cat(l_weights, dim=0) if l_weights else None

        return AugCgMeas(m_locs=m_locs,
                         v_meas=v_meas,
                         t_smoothed_locs=t_smoothed_locs,
                         t_weights=t_weights)

    def to_device(self, device, non_blocking=False):
        """ Move all tensors in the object to the specified device. """
        m_locs = self.m_locs.to(device, non_blocking=non_blocking)
        v_meas = self.v_meas.to(
            device,
            non_blocking=non_blocking) if self.v_meas is not None else None
        t_smoothed_locs = self.t_smoothed_locs.to(
            device, non_blocking=non_blocking
        ) if self.t_smoothed_locs is not None else None
        t_weights = self.t_weights.to(
            device,
            non_blocking=non_blocking) if self.t_weights is not None else None

        return AugCgMeas(m_locs=m_locs,
                         v_meas=v_meas,
                         t_smoothed_locs=t_smoothed_locs,
                         t_weights=t_weights)

    @property
    def num_meas(self):
        return self.m_locs.shape[0]

    def __repr__(self):
        return f"{self.__class__.__name__}(num_meas={self.num_meas})"
