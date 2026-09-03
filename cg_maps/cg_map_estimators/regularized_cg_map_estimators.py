import math
import numpy as np
from cg_maps.cg_map_estimators.cg_map_estimator import CgMapEstimator
import cvxpy as cp

from cg_maps.cg_map_estimators.metalearning.data_processing import CgMeasAdapter
from cg_maps.cg_map_estimators.data_structures import CgMeas
from cg_maps.cg_map_generators import ChannelParameters
from channels.channel import Channel, FreeSpaceChannel
from channels.tomographic_channel import TomographicChannel
from common.fields import VectorField
from common.grid import RectangularGrid3D


# Place here the Tikhonov regularized CG map estimator (subclass of CgMapEstimator)
class ReguLSCgMapEstimator(CgMapEstimator):
    name = "Regularized Least Squares"

    def __init__(
        self,
        channel_params: ChannelParameters,
        grid: RectangularGrid3D,
        regularizer,
        regularization_val,
    ):
        self.channel_params = channel_params
        self.grid = grid
        self.grid_shape = [
            self.grid.num_pts_x, self.grid.num_pts_y, self.grid.num_pts_z
        ]
        self.regularizer = regularizer
        self.regularization_val = regularization_val

    def estimate_slf(self, m_weights, v_meas):
        """ Regularized SLF estimator using CVXPY. Here, num_z_pts must be 1.
        Args:
            t_weights: weights of the grid points. It is a tensor of shape (num_meas,
            num_z_pts, num_y_pts, num_x_pts) where num_z_pts, num_y_pts, num_x_pts
            are the number of points in the grid in the z, y, x directions.
            v_meas: Absorption measurement data. It is a tensor of shape (num_meas,) where num_meas is
            the number of measurement pairs
        """

        def fitting_term(m_weights, v_meas, v_slf):
            """ Compute the loss function for the SLF estimation.
            Args:
                m_W: Matrix of shape (num_meas, num_grid_pts)
                v_meas: Vector of shape (num_meas,)
                m_grid_pts: Variable of shape (num_y_pts, num_x_pts)                
            """
            assert m_weights.shape[1] == v_slf.shape[
                0], "Weight matrix and SLF size mismatch"
            v_pred = m_weights @ v_slf
            return cp.mean((v_pred - v_meas)**2)

        def objective_fn(m_weights,
                         v_meas,
                         v_slf,
                         lambda_val,
                         regularizer=None):
            """" Objective function for the SLF estimation.
            Args:
                m_weights: Matrix of shape (num_meas, num_grid_pts)
                v_meas: Vector of shape (num_meas,)
                m_slf: Variable of shape (num_y_pts, num_x_pts)
                lambda_val: Regularization parameter
                regularizer: Regularization function
            """

            loss = 0.5 * fitting_term(m_weights, v_meas, v_slf)
            if regularizer is not None:
                return loss + lambda_val * regularizer(v_slf)
            else:
                return loss

        assert m_weights.ndim >= 2, "Weight matrix must be in 2D"
        v_slf = cp.Variable(m_weights.shape[1])  # shape: num_y_pts * num_x_pts
        lambda_val = cp.Parameter(nonneg=True)
        lambda_val.value = self.regularization_val

        problem = cp.Problem(
            cp.Minimize(
                objective_fn(m_weights=m_weights,
                             v_meas=v_meas,
                             v_slf=v_slf,
                             lambda_val=lambda_val,
                             regularizer=self.regularizer)))
        problem.solve(solver=cp.SCS,
                      eps_abs=1e-6,
                      eps_rel=1e-6,
                      max_iters=50000)
        return v_slf.value

    def estimate(self, cg_meas: CgMeas) -> Channel:
        """ Estimate the channel gain map using the regularized SLF estimator.
        Args:
            cg_meas: CgMeas object containing the measurements and locations.
        Returns:
            RegularizedLsChannel object containing the estimated channel gain map.        
        """

        t_grid_pts_weights = np.array([
            CgMeasAdapter.get_weights_grid(self.grid, loc[0:3], loc[3:6])
            for loc in cg_meas.m_locs
        ])
        free_space_ch = FreeSpaceChannel(
            freq_carrier=self.channel_params.freq_carrier,
            bandwidth=self.channel_params.bandwidth,
            tx_dbpower=self.channel_params.tx_dbpower,
            noise_dbpower=self.channel_params.noise_dbpower)

        v_meas = free_space_ch.dbgain(cg_meas.m_locs[:, 0:3],
                                      cg_meas.m_locs[:, 3:6]) - cg_meas.v_meas
        # Filter out measurements with NaN or Inf values
        v_mask = np.isfinite(v_meas)
        v_meas = v_meas[v_mask]
        t_grid_pts_weights = t_grid_pts_weights[v_mask]

        assert v_meas.shape[0] == t_grid_pts_weights.shape[
            0], "Number of measurements and weight matrices must match after filtering invalid measurements."
        assert v_meas.shape[
            0] > 0, "No valid measurements available for SLF estimation after filtering out NaN or Inf values."

        v_slf = self.estimate_slf(
            t_grid_pts_weights.reshape(-1, math.prod(self.grid_shape)), v_meas)

        assert v_slf is not None, f"SLF estimation failed, no solution found for {self.name} estimator."
        # Reshape to 1x num_z_pts x num_y_pts x num_x_pts
        t_slf = v_slf.reshape(1, *t_grid_pts_weights.shape[1:])

        # Create a VectorField for the estimated SLF
        slf = VectorField(grid=self.grid, t_values=t_slf, name="Estimated SLF")
        return TomographicChannel(
            slf=slf,
            freq_carrier=self.channel_params.freq_carrier,
            bandwidth=self.channel_params.bandwidth,
            tx_dbpower=self.channel_params.tx_dbpower,
            noise_dbpower=self.channel_params.noise_dbpower)

    @staticmethod
    def _create_horizontal_diff_operator(num_rows, num_cols):
        """ Create a horizontal difference operator for a grid of shape (num_rows, num_cols).
        Args:
            num_rows: Number of rows in the grid.
            num_cols: Number of columns in the grid.
        Returns:
            A sparse matrix of shape (num_rows * num_cols, num_rows * num_cols) that computes the horizontal differences when multiplied with a vectorized grid.
        
        """
        m_diff = np.diag(np.ones(num_cols - 1), k=1) - np.eye(num_cols)
        m_diff[-1, 0] = 1
        return np.kron(np.eye(num_rows), m_diff)

    @staticmethod
    def _create_vertical_diff_operator(num_rows, num_cols):
        """ Create a vertical difference operator for a grid of shape (num_rows, num_cols).
        Args:
            num_rows: Number of rows in the grid.
            num_cols: Number of columns in the grid.
        Returns:    
            A sparse matrix of shape (num_rows * num_cols, num_rows * num_cols) that computes the vertical differences when multiplied with a vectorized grid.        
        """
        I_num_rows = np.eye(num_rows)
        m_diff = np.roll(I_num_rows, -1, axis=0) - I_num_rows
        return np.kron(m_diff, np.eye(num_cols))


class TikhonovCgMapEstimator(ReguLSCgMapEstimator):
    """ Tikhonov regularized CG map estimator.  """
    name = "Tikhonov"

    def __init__(self, *args, **kwargs):
        super().__init__(*args,
                         regularizer=self.tikhonov_regularizer,
                         **kwargs)

    def tikhonov_regularizer(self, v_slf):
        """ Tikhonov regularization function 
        Args:
            v_slf: Variable of shape (num_grid_pts,) representing the SLF values at the grid points.
        Returns:
            Tikhonov regularization term, which is the squared L2 norm of the SLF values.        
        """
        num_rows, num_cols = list(reversed(self.grid_shape))[1:]
        m_Dx = self._create_horizontal_diff_operator(num_rows, num_cols)
        m_Dy = self._create_vertical_diff_operator(num_rows, num_cols)

        return cp.norm2(m_Dx @ v_slf)**2 / v_slf.shape[0] + cp.norm2(
            m_Dy @ v_slf)**2 / v_slf.shape[0]


class TVCgMapEstimator(ReguLSCgMapEstimator):
    """ Total variation regularized CG map estimator.  """
    name = "Total Variation"

    def __init__(self, beta=0.08, *args, **kwargs):
        self.beta = beta
        super().__init__(*args,
                         regularizer=self.total_variation_regularizer,
                         **kwargs)

    def total_variation_regularizer(self, v_slf):
        """ Total variation regularization function 
        Args:
            v_slf: Variable of shape (num_grid_pts,) representing the SLF values at the grid points.
        Returns:
            Total variation regularization term, which is the average L2 norm of the horizontal and vertical differences of the SLF values and a small constant.
        """
        num_rows, num_cols = list(reversed(self.grid_shape))[1:]
        m_Dx = self._create_horizontal_diff_operator(num_rows, num_cols)
        m_Dy = self._create_vertical_diff_operator(num_rows, num_cols)

        N = m_Dx.shape[0]
        m_x = cp.reshape(m_Dx @ v_slf, (N, 1))  # Horizontal differences
        m_y = cp.reshape(m_Dy @ v_slf, (N, 1))  # Vertical differences

        m_beta = np.sqrt(self.beta) * np.ones(
            m_x.shape)  # cp.Constant(m_x.shape, value=cp.sqrt(self.beta))
        # Combine horizontal, vertical differences and beta term
        G = cp.hstack([m_x, m_y, m_beta])
        # Take L2 norms of the rows and average
        return cp.mean(cp.norm(G, p=2, axis=1))


class L1CgMapEstimator(ReguLSCgMapEstimator):
    """ L1 regularized CG map estimator.  """
    name = "L1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, regularizer=self.l1_regularizer, **kwargs)

    def l1_regularizer(self, v_slf):
        """ L1 regularization function 
        Args:
            v_slf: Variable of shape (num_grid_pts,) representing the SLF values at the grid points.
        Returns:
            L1 regularization term, which is the L1 norm of the SLF values.
        """

        return cp.norm1(v_slf) / v_slf.shape[0]
