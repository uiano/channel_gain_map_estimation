from matplotlib import pyplot as plt
import numpy as np
import torch
from torch import nn

from cg_maps.cg_map_estimators.data_structures import CgMeas
from cg_maps.cg_map_estimators.metalearning.aug_cg_meas import AugCgMeas
from cg_maps.cg_map_estimators.metalearning.metanetworks import NormalizedPredictor, RawPredictor, UnnormalizedPredictor
from common.grid import RectangularGrid3D
from gsim.gfigure import GFigure
from gsim.include.neural_net.data_adapter import AdaptationSpec, DataAdapter
from gsim.include.neural_net.datasets import AdaptedDataset
from gsim.include.neural_net.normalizers import Normalizer


class CgMeasAdapter(DataAdapter):

    def __init__(
        self,
        grid=None,
        train_split: float | int = 0.3,
        max_test_split: int | None = None,
        b_smooth_locs: bool = False,
        smoothing_width: float = 1.5,
        b_include_weights: bool = False,
    ):
        self.grid = grid
        if self.grid is None:
            assert b_smooth_locs is False, "Smoothing requires a grid to be defined."
            assert b_include_weights is False, "Including weights requires a grid to be defined."

        self.b_smooth_locs = b_smooth_locs
        self.smoothing_width = smoothing_width
        self.b_include_weights = b_include_weights
        self.train_split = train_split
        self.max_test_split = max_test_split

    @staticmethod
    def get_smooth_locs_grid(grid, t_locs, smoothing_width):
        """ Returns smoothed grid representation of the terminal locations 
        measured in an environment
        Args:
        - grid: RectangularGrid3D object
        - t_locs: tensor of shape (num_meas_pairs, 2, 3): number of location pairs in an environment
        - std_scaling: scaling factor for the standard deviation for smoothing
        Returns:
        - t_locs_grid: np.array of shape (num_meas, grid.num_z_pts, grid.num_y_pts, grid.num_pts_x)
        """

        def perform_spatial_smoothing(grid: RectangularGrid3D, m_locs_pair,
                                      std_scaling):
            """ Performs Gaussian smoothing for each pair of terminal locations
            Args:
            - grid: RectangularGrid3D object
            - m_locs_pair: np.array of shape (2, 3) indicates single pair of terminal locations
            - std_scaling: scaling factor for the standard deviation
            Returns:
            - tensor: np.ndarray of shape (1, num_z_pts, num_y_pts, num_x_pts)
            """

            grid_spacing = np.array(
                [spacing if spacing > 0 else 1.0 for spacing in grid.spacing])
            std = std_scaling * np.min(grid_spacing)

            m_dist = grid.distances_to_grid_pts(
                m_locs_pair)  # num_grid_pts x 2
            m_kernel_vals = np.exp(-m_dist**2 / (2 * std**2))
            t_smoothed_locs = grid.unlist_vals(
                np.sum(m_kernel_vals, 1, keepdims=True))

            b_debug = False
            if b_debug:
                m_smoothed_locs = t_smoothed_locs[0]
                G = GFigure(global_color_bar=True)
                for ind_z in range(m_smoothed_locs.shape[0]):
                    G.next_subplot(xaxis=grid.x_axis,
                                   yaxis=grid.y_axis,
                                   zaxis=m_smoothed_locs[ind_z, :, :],
                                   zinterpolation="none")

                G.plot()

            return t_smoothed_locs

        assert t_locs.ndim == 3, "The measurement locations should be of shape (num_meas, 2, 3)"

        lt_locs_grid = [
            np.squeeze(perform_spatial_smoothing(grid,
                                                 m_locs_pair,
                                                 std_scaling=smoothing_width),
                       axis=0) for m_locs_pair in t_locs
        ]

        return np.array(lt_locs_grid)

    @staticmethod
    def get_weights_grid(grid, pt1, pt2):
        """Returns the weights of the grid points for a pair of terminal locations
        Args:
        - grid: RectangularGrid3D object
        - pt1: np.array of shape (3,)
        - pt2: np.array of shape (3,)
        Returns:
        - t_path_grid_dist: np.array of shape (num_z_pts, num_y_pts, num_x_pts)
            that holds the weights of the grid points
        """

        def check_or_raise(pt):
            if not grid.is_within_limits(pt):
                raise ValueError(
                    f"Point {pt} is not within the limits of the grid.")

        def get_next_crossings():
            nc = (grid.spacing *
                  (ind_current + 0.5 * increasing) - pt1) / pt_delta
            nc[increasing == 0] = 2  # constant entries will never be selected
            return nc

        check_or_raise(pt1)
        check_or_raise(pt2)
        t_path_grid_dist = np.zeros(
            (grid.num_pts_z, grid.num_pts_y, grid.num_pts_x))
        increasing = ((pt2 - pt1) > 0).astype(int) - ((pt2 - pt1) < 0).astype(
            int)  # +1 if increasing, -1 if decreasing, 0 othw

        length = grid.distance(pt1, pt2)

        pt_delta = pt2 - pt1
        pt_delta[increasing == 0] = 1  # to avoid dividing by 0

        grid_spacing = np.array(
            [spacing if spacing > 0 else np.inf for spacing in grid.spacing])

        ind_current = np.round(pt1 / grid_spacing).astype(
            int)  # indices of current voxel. order: [x, Ny - y,z]

        all_crossings = [0]
        crossings_by_coord = [[], [], []]

        t = 0
        while t < 1:

            next_crossings = get_next_crossings()
            # take min among the 3 coordinates
            ind_coord_next_crossing = np.argmin(next_crossings)

            # Get the next parametric value (t) for the line given with two points
            t_next = np.min((next_crossings[ind_coord_next_crossing], 1))

            t_path_grid_dist[ind_current[2],
                             grid.num_pts_y - 1 - ind_current[1],
                             ind_current[0]] = (t_next - t) * length
            # update the current position
            ind_current[ind_coord_next_crossing] += increasing[
                ind_coord_next_crossing]
            t = t_next
            all_crossings.append(t_next)
            if t < 1:
                crossings_by_coord[ind_coord_next_crossing].append(t)

        b_plot_path = False
        if b_plot_path:
            print(f"pt1={pt1}, pt2 = {pt2}")

            def add_crossing_markers(t_vals, styles):
                v_t = np.array(t_vals)
                F.add_curve(
                    xaxis=pt1[0] + v_t *
                    (pt2[0] - pt1[0]),  # - grid.spacing[0] / 2,
                    yaxis=pt1[1] + v_t *
                    (pt2[1] - pt1[1]),  #- grid.spacing[1] / 2,
                    styles=styles)

            F = GFigure()
            add_crossing_markers(all_crossings, "-")
            for crossings, styles in zip(crossings_by_coord, ["x", "v", "*"]):
                add_crossing_markers(crossings, styles)
            F.plot()
            plt.show()

        return t_path_grid_dist

    def extract_feats(self,
                      raw_input: CgMeas,
                      no_targets: bool = True) -> AugCgMeas:
        t_smoothed_locs = None
        t_weights = None
        if self.b_smooth_locs:
            t_smoothed_locs = self.get_smooth_locs_grid(
                self.grid,
                raw_input.m_locs.reshape(-1, 2, 3),
                smoothing_width=self.smoothing_width)
        if self.b_include_weights:
            t_weights = np.array([
                self.get_weights_grid(self.grid, v_locs[0:3], v_locs[3:6])
                for v_locs in raw_input.m_locs
            ])

        return AugCgMeas(m_locs=raw_input.m_locs,
                         v_meas=raw_input.v_meas,
                         t_smoothed_locs=t_smoothed_locs,
                         t_weights=t_weights)

    def adapt_input(
            self, raw_input: CgMeas,
            spec: AdaptationSpec) -> tuple[AugCgMeas, AugCgMeas] | AugCgMeas:

        if not spec.input_already_preprocessed:
            # Extract features
            feats: AugCgMeas = self.extract_feats(raw_input)
        else:
            # If the input is already preprocessed, we assume that it is in the form of AugCgMeas
            assert isinstance(
                raw_input, AugCgMeas
            ), "If the input is already preprocessed, it should be in the form of AugCgMeas"
            feats = raw_input

        if spec.preprocess_only:
            return feats

        if not spec.inference:
            # Training/evaluation -> form input-target pair
            train_cg_meas, test_cg_meas = feats.split(
                self.train_split, max_test_split=self.max_test_split)
            return train_cg_meas, test_cg_meas
        else:
            # Inference -> return input only
            return feats

    def get_no_targets(self, inner_dataset_has_no_targets: bool,
                       spec: AdaptationSpec) -> bool:
        return spec.preprocess_only or spec.inference

    def adapt_output(self, output: NormalizedPredictor,
                     spec: AdaptationSpec) -> RawPredictor:

        raw = RawPredictor()

        def _get_prediction(m_terminal_locs: np.ndarray,
                            _inner=output,
                            inference: bool = True):
            raw_input = CgMeas(m_locs=m_terminal_locs, v_meas=None)
            unnormalized_feats = self.extract_feats(raw_input)

            unnormalized_preds = _inner.get_prediction(unnormalized_feats,
                                                       inference=inference)
            return unnormalized_preds

        raw.get_prediction = _get_prediction
        return raw


def compute_loc_normalization_params(
        grid: RectangularGrid3D) -> tuple[torch.Tensor, float]:
    """Returns (center, scale) used to normalize 3D locations against `grid`.

    Locations `p` are normalized as `(p - center) / scale`. Same scale on all
    axes preserves Euclidean distances. Identical to the transform applied by
    `CgMeasNormalizer` to `m_locs`.
    """
    v_min = np.array([grid.min_x, grid.min_y, grid.min_z])
    v_max = np.array([grid.max_x, grid.max_y, grid.max_z])
    v_mid = (v_max + v_min) / 2.0
    max_span = float(np.max(v_max - v_min))
    center = torch.tensor(v_mid, dtype=torch.float32)
    scale = max_span / 2.0 if max_span > 0 else 1.0
    return center, scale


class CgMeasNormalizer(Normalizer):
    """
    Normalizes AugCgMeas objects.

    - m_locs: centered at grid center, scaled by max half-span (same scale
      across x/y/z to preserve Euclidean distances).
    - v_meas: zero mean / unit std (fitted from dataset).
    - t_smoothed_locs, t_weights: divided by their 99.9th percentile
      (fitted from dataset; skipped if the field is absent).
    """

    l_params_to_save = [
        "m_locs_center",
        "m_locs_scale",
        "v_meas_mean",
        "v_meas_std",
        "t_smoothed_locs_scale",
        "t_weights_scale",
    ]

    def __init__(self,
                 grid: RectangularGrid3D,
                 max_num_meas_fit: int = 100000,
                 **kwargs):
        """
        Args:
        
            - grid: it is required because we need both the length of the region
              and the center. The latter depends on the grid spacing, so just
              passing the side lengths is not sufficient.
              
            - max_num_meas_fit: maximum number of measurements to use for fitting the
              normalization parameters. 
        
        """
        super().__init__(**kwargs)
        self.grid = grid
        self.max_num_meas_fit = max_num_meas_fit

    def _fit(self, dataset: AdaptedDataset):
        all_v_meas = []
        all_t_smoothed = []
        all_t_weights = []

        # Location normalization parameters (independent of dataset)
        self.m_locs_center, self.m_locs_scale = \
            compute_loc_normalization_params(self.grid)

        self.v_meas_mean: float | None = None
        self.v_meas_std: float | None = None
        self.t_smoothed_locs_scale: float | None = None
        self.t_weights_scale: float | None = None

        # Ensure that the dataset does not return (train,test) pairs
        dataset.adaptation_spec.inference = True

        # Parameters dependent on the dataset
        num_meas = 0
        for aug in dataset:  # Works both with Sized and IterableDataset.
            num_meas += aug.v_meas.shape[0] if aug.v_meas is not None else 0
            if num_meas >= self.max_num_meas_fit:
                break

            if aug.v_meas is not None:
                v = aug.v_meas.numpy() if isinstance(
                    aug.v_meas, torch.Tensor) else np.array(aug.v_meas)
                # v = v[~np.isclose(v, -250.0, atol=2)]
                v = v[np.isfinite(v)]
                if len(v) > 0:
                    all_v_meas.append(v)
            if aug.t_smoothed_locs is not None:
                t = aug.t_smoothed_locs
                all_t_smoothed.append(t.numpy().ravel(
                ) if isinstance(t, torch.Tensor) else np.array(t).ravel())
            if aug.t_weights is not None:
                t = aug.t_weights
                all_t_weights.append(t.numpy().ravel(
                ) if isinstance(t, torch.Tensor) else np.array(t).ravel())

        if all_v_meas:
            v_all = np.concatenate(all_v_meas)
            self.v_meas_mean = float(v_all.mean())
            std = float(v_all.std())
            self.v_meas_std = std if std > 0 else 1.0

        if all_t_smoothed:
            v_all = np.concatenate(all_t_smoothed)
            p = float(np.percentile(v_all, 99.9))
            self.t_smoothed_locs_scale = p if p > 0 else 1.0

        if all_t_weights:
            v_all = np.concatenate(all_t_weights)
            p = float(np.percentile(v_all, 99.9))
            self.t_weights_scale = p if p > 0 else 1.0

    def _normalize_aug(self, aug: AugCgMeas) -> AugCgMeas:
        center6 = torch.cat([self.m_locs_center,
                             self.m_locs_center]).to(aug.m_locs.device)
        m_locs = (aug.m_locs - center6) / self.m_locs_scale

        v_meas = aug.v_meas
        if v_meas is not None:
            assert self.v_meas_std is not None
            assert self.v_meas_mean is not None
            v_meas = (v_meas - self.v_meas_mean) / self.v_meas_std

        t_smoothed = aug.t_smoothed_locs
        if t_smoothed is not None and self.t_smoothed_locs_scale is not None:
            t_smoothed = t_smoothed / self.t_smoothed_locs_scale

        t_weights = aug.t_weights
        if t_weights is not None and self.t_weights_scale is not None:
            t_weights = t_weights / self.t_weights_scale

        return AugCgMeas(m_locs=m_locs,
                         v_meas=v_meas,
                         t_smoothed_locs=t_smoothed,
                         t_weights=t_weights)

    def _unnormalize_aug(self, aug: AugCgMeas) -> AugCgMeas:
        center6 = torch.cat([self.m_locs_center, self.m_locs_center])
        m_locs = aug.m_locs * self.m_locs_scale + center6.to(aug.m_locs.device)

        v_meas = aug.v_meas
        if v_meas is not None:
            assert self.v_meas_std is not None
            assert self.v_meas_mean is not None
            v_meas = v_meas * self.v_meas_std + self.v_meas_mean

        t_smoothed = aug.t_smoothed_locs
        if t_smoothed is not None and self.t_smoothed_locs_scale is not None:
            t_smoothed = t_smoothed * self.t_smoothed_locs_scale

        t_weights = aug.t_weights
        if t_weights is not None and self.t_weights_scale is not None:
            t_weights = t_weights * self.t_weights_scale

        return AugCgMeas(m_locs=m_locs,
                         v_meas=v_meas,
                         t_smoothed_locs=t_smoothed,
                         t_weights=t_weights)

    def normalize_input_batch(self, l_batch: list) -> list:
        assert self.are_parameters_set, "Normalization parameters have not been set. Please fit the normalizer on a dataset first."
        return [self._normalize_aug(aug) for aug in l_batch]

    def normalize_targets_batch(self, targets_batch: list) -> list:
        assert self.are_parameters_set, "Normalization parameters have not been set. Please fit the normalizer on a dataset first."
        return [self._normalize_aug(aug) for aug in targets_batch]

    def unnormalize_output(
            self, normalized_predictor: NormalizedPredictor
    ) -> UnnormalizedPredictor:
        assert self.are_parameters_set, "Normalization parameters have not been set. Please fit the normalizer on a dataset first."
        raw = UnnormalizedPredictor()
        v_meas_mean = self.v_meas_mean
        v_meas_std = self.v_meas_std

        def _get_prediction(unnormalized_feats: AugCgMeas,
                            _inner=normalized_predictor,
                            inference: bool = True):

            norm_aug = self._normalize_aug(unnormalized_feats)
            norm_preds = _inner.get_prediction(norm_aug, inference=inference)
            if v_meas_mean is not None and v_meas_std is not None:
                return norm_preds * v_meas_std + v_meas_mean
            return norm_preds

        raw.get_prediction = _get_prediction
        return raw

    def unnormalize_output_batch(
        self, output_batch: list[NormalizedPredictor]
    ) -> list[UnnormalizedPredictor]:
        assert self.are_parameters_set, "Normalization parameters have not been set. Please fit the normalizer on a dataset first."
        return [
            self.unnormalize_output(normalized_predictor)
            for normalized_predictor in output_batch
        ]

    def unnormalize_targets_batch(self, targets_batch):
        assert self.are_parameters_set, "Normalization parameters have not been set. Please fit the normalizer on a dataset first."
        return [self._unnormalize_aug(aug) for aug in targets_batch]


class PLEModule(nn.Module):
    """ Path loss exponent (PLE) aware gain
    estimation branch.     
    """

    def __init__(self, *args, min_dist=1e-3, **kwargs):
        super().__init__()
        self.linear = nn.Linear(1, 1)  # learnable scaling and bias
        self.min_dist = min_dist

    def forward(self, cg_meas):
        t_dist = torch.norm(cg_meas.m_locs[:, 0:3] - cg_meas.m_locs[:, 3:6],
                            dim=1,
                            keepdim=True)
        t_dist = torch.clamp(t_dist, min=self.min_dist)  # to avoid log(0)
        v_ple_estimate = self.linear(torch.log(t_dist))
        return v_ple_estimate
