import numpy as np
import torch
from torch import nn

from cg_maps.cg_map_estimators.metalearning.aug_cg_meas import AugCgMeas
from cg_maps.cg_map_estimators.metalearning.data_processing import PLEModule, compute_loc_normalization_params
from cg_maps.cg_map_estimators.metalearning.metanetworks import CaviaSubnet
from common.grid import RectangularGrid3D


class ImaiCaviaSubnet(CaviaSubnet):
    """CAVIA subnet that combines a PLE branch with a CNN that ingests, for
    each measurement, a 3-channel image over the grid:

        - distance (in normalized units) from one terminal to each grid point,
        - distance from the other terminal to each grid point,
        - the (per-task) context parameters reshaped as a (Ny, Nx) map.

    The CNN output is flattened and passed through an MLP whose final neuron
    is `cnn_output`. The subnet returns `ple_output + cnn_output`.

    The grid is required so that (i) the spatial input size is known and
    (ii) grid coordinates can be normalized with the same affine transform
    that `CgMeasNormalizer` applies to `m_locs`, so distances are computed
    in normalized units.
    """

    def __init__(self,
                 grid: RectangularGrid3D,
                 conv_out_channels: list[int] = [8, 16, 16, 6],
                 conv_kernels: list[int] = [4, 4, 3, 3],
                 conv_strides: list[int] = [2, 2, 2, 2],
                 conv_paddings: list[int] = [1, 1, 1, 1],
                 mlp_hidden_dims: list[int] = [10, 10, 10, 3],
                 cnn_lr=1e-4,
                 cnn_weight_decay=5e-1,
                 ple_lr=1e-2,
                 ple_weight_decay=5e-10,
                 **kwargs):

        if grid.num_pts_z > 1:
            raise NotImplementedError(
                "ImaiCaviaSubnet currently supports only grids with "
                "num_pts_z == 1.")

        n_layers = len(conv_out_channels)
        assert (len(conv_kernels) == n_layers and len(conv_strides) == n_layers
                and len(conv_paddings) == n_layers), (
                    "conv_out_channels, conv_kernels, conv_strides and "
                    "conv_paddings must have the same length.")

        self.cnn_lr = cnn_lr
        self.cnn_weight_decay = cnn_weight_decay
        self.ple_lr = ple_lr
        self.ple_weight_decay = ple_weight_decay

        super().__init__(**kwargs)

        self.num_pts_x = grid.num_pts_x
        self.num_pts_y = grid.num_pts_y

        # Grid coords in the same normalized space as m_locs.
        center, scale = compute_loc_normalization_params(grid)
        # grid.t_coords has shape (3, Nz, Ny, Nx); squeeze Nz=1 -> (3, Ny, Nx).
        t_grid = torch.tensor(np.array(grid.t_coords),
                              dtype=torch.float32).squeeze(1)
        t_grid_norm = (t_grid - center.view(3, 1, 1)) / scale
        self.register_buffer("t_grid_norm", t_grid_norm)

        self.ple_module = PLEModule()

        # Conv stack.
        conv_layers = []
        in_ch = 3
        spatial = grid.num_pts_y  # assumes Ny == Nx for the size check below.
        for out_ch, k, s, p in zip(conv_out_channels, conv_kernels,
                                   conv_strides, conv_paddings):
            conv_layers.append(
                nn.Conv2d(in_channels=in_ch,
                          out_channels=out_ch,
                          kernel_size=k,
                          stride=s,
                          padding=p))
            conv_layers.append(nn.ReLU())
            spatial = (spatial + 2 * p - k) // s + 1
            in_ch = out_ch
        self.cnn = nn.Sequential(*conv_layers)
        self.cnn_out_spatial = spatial
        self.cnn_out_channels = in_ch

        # MLP. Assumes square spatial output (Nx == Ny).
        assert grid.num_pts_x == grid.num_pts_y, (
            "ImaiCaviaSubnet currently assumes a square grid in x/y.")
        flat_dim = self.cnn_out_channels * spatial * spatial

        mlp_layers = []
        prev = flat_dim
        for h in mlp_hidden_dims:
            mlp_layers.append(nn.Linear(prev, h))
            mlp_layers.append(nn.ReLU())
            prev = h
        mlp_layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*mlp_layers)

    def get_context_shape(self):
        return (self.num_pts_y, self.num_pts_x)

    def forward(self, data_in: AugCgMeas,
                context: torch.Tensor) -> torch.Tensor:
        ple_output = self.ple_module(data_in).squeeze(1)

        # m_locs: (B, 6) — first triplet treated as Tx, second as Rx
        # (assignment is arbitrary by spec).
        tx = data_in.m_locs[:, 0:3].view(-1, 3, 1, 1)  # (B, 3, 1, 1)
        rx = data_in.m_locs[:, 3:6].view(-1, 3, 1, 1)
        grid = self.t_grid_norm.unsqueeze(0)  # (1, 3, Ny, Nx)

        tx_dist = torch.norm(grid - tx, dim=1, keepdim=True)  # (B, 1, Ny, Nx)
        rx_dist = torch.norm(grid - rx, dim=1, keepdim=True)

        ctx_map = context.view(1, 1, self.num_pts_y,
                               self.num_pts_x).expand(tx_dist.shape[0], -1, -1,
                                                      -1)

        cnn_in = torch.cat([tx_dist, rx_dist, ctx_map],
                           dim=1)  # (B, 3, Ny, Nx)
        cnn_feat = self.cnn(cnn_in)  # (B, C_out, h, w)
        cnn_output = self.mlp(cnn_feat.flatten(start_dim=1)).squeeze(1)

        return ple_output + cnn_output

    def get_default_optimizer(self,
                              cnn_lr=1e-4,
                              cnn_weight_decay=5e-1,
                              ple_lr=1e-2,
                              ple_weight_decay=5e-10,
                              beta_1=0.9,
                              beta_2=0.999):
        return torch.optim.AdamW([
            {
                "params":
                list(self.cnn.parameters()) + list(self.mlp.parameters()),
                "lr": cnn_lr,
                "weight_decay": cnn_weight_decay,
                "betas": (beta_1, beta_2),
            },
            {
                "params": self.ple_module.parameters(),
                "lr": ple_lr,
                "weight_decay": ple_weight_decay,
                "betas": (beta_1, beta_2),
            },
        ])
