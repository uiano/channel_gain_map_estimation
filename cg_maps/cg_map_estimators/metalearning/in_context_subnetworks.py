import torch
from torch import nn
from cg_maps.cg_map_estimators.metalearning.aug_cg_meas import AugCgMeas
from cg_maps.cg_map_estimators.metalearning.metanetworks import InContextSubnet, InContextSubnetInput
from common.transformers import AttnBlock, AttnConf

def _make_mlp(in_dim: int, out_dim: int, hidden_dim: int,
              num_hidden_layers: int) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(num_hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)

class CNPInContextSubnet(InContextSubnet):
    """Conditional Neural Process subnet for in-context learning.

    Encoder: each (m_locs, v_meas) training pair → code; codes are mean-pooled
    into a context vector.  Decoder: context + test m_locs → prediction.
    """

    def __init__(self,
                 encoder_hidden_dim: int = 128,
                 encoder_num_hidden_layers: int = 2,
                 context_dim: int = 64,
                 decoder_hidden_dim: int = 128,
                 decoder_num_hidden_layers: int = 2,
                 **kwargs):
        super().__init__(**kwargs)

        self.encoder = _make_mlp(
            in_dim=7,
            out_dim=context_dim,
            hidden_dim=encoder_hidden_dim,
            num_hidden_layers=encoder_num_hidden_layers,
        )
        self.decoder = _make_mlp(
            in_dim=context_dim + 3,
            out_dim=1,
            hidden_dim=decoder_hidden_dim,
            num_hidden_layers=decoder_num_hidden_layers,
        )

    def forward(self, data_in: InContextSubnetInput) -> torch.Tensor:
        td = data_in.training_data
        ti = data_in.testing_inputs
        n_test = ti.m_locs.shape[0]

        # Set origin at the first testing location (per test sample).
        test_loc_1 = ti.m_locs[:, :3]
        test_loc_2 = ti.m_locs[:, 3:] - test_loc_1
        shift = torch.cat([test_loc_1, test_loc_1], dim=1).unsqueeze(1)
        train_locs_shifted = td.m_locs.unsqueeze(0) - shift

        v_meas_exp = td.v_meas.unsqueeze(0).unsqueeze(-1).expand(n_test, -1, 1)
        x_enc = torch.cat([train_locs_shifted, v_meas_exp], dim=-1)
        context = self.encoder(x_enc).mean(dim=1)

        x_dec = torch.cat([context, test_loc_2], dim=1)
        return self.decoder(x_dec).squeeze(1)

    def get_default_optimizer(self,
                              lr: float = 1e-4,
                              weight_decay: float = 1e-50,
                              beta_1: float = 0.9,
                              beta_2: float = 0.999):
        return torch.optim.Adam(self.parameters(),
                                lr=lr,
                                weight_decay=weight_decay,
                                betas=(beta_1, beta_2))


class InvariantTransformerInContextSubnet(InContextSubnet):
    """Transformer-based subnet whose per-test-input feature representation is
    invariant to translation in xy, rotation about the vertical axis, reflection
    across the xz plane, swap of the two endpoints of each link, and swap of
    the test-pair endpoints.

    For each test input, the training set is re-expressed in a canonical frame
    anchored at one of the test endpoints (`v_loc_primary`), giving a
    `(num_test, num_train, num_feat)` tensor. The transformer then processes
    this tensor with `num_test` as the batch dimension. Predictions are read
    off as the mean over the embedding axis followed by the mean over the
    train axis.
    """

    MASK_TYPES = ("no_mask", "causal")
    NUM_FEAT = 19

    def __init__(self,
                 attn_conf: AttnConf,
                 num_blocks: int = 4,
                 mask_type: str = "no_mask",
                 eps: float = 1e-6,
                 sign_temperature: float = 10.0,
                 **kwargs):
        super().__init__(**kwargs)
        if mask_type not in self.MASK_TYPES:
            raise ValueError(
                f"mask_type must be one of {self.MASK_TYPES}; got {mask_type!r}"
            )
        self.mask_type = mask_type
        self.eps = eps
        # Temperature for the soft y-flip decision (tanh(beta * mean(y))).
        self.sign_temperature = sign_temperature
        d = attn_conf.dim_embedding
        self.in_proj = nn.Linear(self.NUM_FEAT, d)
        self.blocks = nn.ModuleList(
            [AttnBlock(attn_conf) for _ in range(num_blocks)])

    # ------------------------------------------------------------------
    # Invariant feature extraction
    # ------------------------------------------------------------------
    def _pick_primary(self, training_data: AugCgMeas,
                      v_test_locs: torch.Tensor):
        """Picks which of the two test endpoints becomes `v_loc_primary`.

        Returns (v_loc_primary, v_loc_secondary) — both of shape (3,).

        The chosen primary is the test endpoint that is, on average across
        training pairs, closer to the nearest training endpoint. This is
        symmetric under swapping the two test endpoints, which preserves
        reciprocity.
        """
        v_test_loc_1 = v_test_locs[:3]
        v_test_loc_2 = v_test_locs[3:]
        m_locs_1 = training_data.m_locs[:, :3]
        m_locs_2 = training_data.m_locs[:, 3:]

        v_dist_11 = torch.norm(m_locs_1 - v_test_loc_1, dim=1)
        v_dist_12 = torch.norm(m_locs_2 - v_test_loc_1, dim=1)
        v_dist_21 = torch.norm(m_locs_1 - v_test_loc_2, dim=1)
        v_dist_22 = torch.norm(m_locs_2 - v_test_loc_2, dim=1)

        v_min_dist_1 = torch.minimum(v_dist_11, v_dist_12)
        v_min_dist_2 = torch.minimum(v_dist_21, v_dist_22)

        if v_min_dist_1.mean() <= v_min_dist_2.mean():
            return v_test_loc_1, v_test_loc_2
        return v_test_loc_2, v_test_loc_1

    def _features_given_primary(self, training_data: AugCgMeas,
                                v_loc_primary: torch.Tensor,
                                v_loc_secondary: torch.Tensor) -> torch.Tensor:
        """Builds the (num_train, NUM_FEAT) feature matrix for one test input
        given the choice of primary/secondary endpoints.
        """
        # Save absolute height before shifting.
        primary_height = v_loc_primary[2:3]

        # Shift origin to v_loc_primary.
        m_locs_1 = training_data.m_locs[:, :3] - v_loc_primary
        m_locs_2 = training_data.m_locs[:, 3:] - v_loc_primary
        v_loc_secondary = v_loc_secondary - v_loc_primary

        # Reorder points within each pair so the closer-to-origin one is first.
        n_1 = torch.norm(m_locs_1, dim=1)
        n_2 = torch.norm(m_locs_2, dim=1)
        first_is_1 = (n_1 <= n_2).unsqueeze(1)
        first = torch.where(first_is_1, m_locs_1, m_locs_2)
        second = torch.where(first_is_1, m_locs_2, m_locs_1)

        # Rotate so v_loc_secondary[:2] lies on the +x axis.
        theta = torch.atan2(v_loc_secondary[1], v_loc_secondary[0])
        c = torch.cos(-theta)
        s = torch.sin(-theta)

        def rotate(p):
            x = p[..., 0] * c - p[..., 1] * s
            y = p[..., 0] * s + p[..., 1] * c
            return torch.stack([x, y, p[..., 2]], dim=-1)

        first = rotate(first)
        second = rotate(second)
        v_loc_secondary = rotate(v_loc_secondary)

        # Soft y-flip: decide based on the mean of tanh(beta * y) over all
        # training y. This approximates mean(sign(y)) (the majority-y-sign
        # rule) without being dominated by large-magnitude outliers, which
        # tanh(beta * mean(y)) would be.
        all_y = torch.cat([first[:, 1], second[:, 1]], dim=0)
        flip = torch.tanh(self.sign_temperature * all_y).mean() < 0
        if flip:
            first = torch.stack([first[:, 0], -first[:, 1], first[:, 2]],
                                dim=-1)
            second = torch.stack([second[:, 0], -second[:, 1], second[:, 2]],
                                 dim=-1)
            v_loc_secondary = torch.stack(
                [v_loc_secondary[0], -v_loc_secondary[1], v_loc_secondary[2]])

        # Per-point features: cartesian (3) + norm (1) + unit-ish vector (3).
        first_norm = torch.norm(first, dim=1, keepdim=True)
        first_unit = first / (first_norm + self.eps)
        second_norm = torch.norm(second, dim=1, keepdim=True)
        second_unit = second / (second_norm + self.eps)

        n_train = training_data.m_locs.shape[0]
        sec_x = v_loc_secondary[0:1].expand(n_train).unsqueeze(1)
        sec_z = v_loc_secondary[2:3].expand(n_train).unsqueeze(1)
        prim_z = primary_height.expand(n_train).unsqueeze(1)

        # Measurement value + observed mask.
        assert training_data.v_meas is not None
        observed = torch.isfinite(training_data.v_meas)
        meas_feat = torch.where(observed, training_data.v_meas,
                                torch.full_like(training_data.v_meas,
                                                -1.0)).unsqueeze(1)
        mask_feat = observed.to(training_data.v_meas.dtype).unsqueeze(1)

        feats = torch.cat(
            [
                first,
                first_norm,
                first_unit,
                second,
                second_norm,
                second_unit,
                sec_x,
                sec_z,
                prim_z,
                meas_feat,
                mask_feat,
            ],
            dim=1,
        )
        assert feats.shape == (n_train, self.NUM_FEAT)
        return feats

    def _invariant_transformation_per_test_input(
            self, training_data: AugCgMeas,
            v_test_locs: torch.Tensor) -> torch.Tensor:
        v_loc_primary, v_loc_secondary = self._pick_primary(
            training_data, v_test_locs)
        # NOTE: A symmetrized variant could call _features_given_primary with
        # both (v_loc_primary, v_loc_secondary) and (v_loc_secondary,
        # v_loc_primary), then average the resulting forward outputs. This
        # would smooth out the kink at mean(v_min_dist_1) == mean(v_min_dist_2).
        return self._features_given_primary(training_data, v_loc_primary,
                                            v_loc_secondary)

    def _invariant_transformation(self, training_data: AugCgMeas,
                                  testing_inputs: AugCgMeas) -> torch.Tensor:
        l_feats = [
            self._invariant_transformation_per_test_input(
                training_data, testing_inputs.m_locs[i])
            for i in range(testing_inputs.m_locs.shape[0])
        ]
        return torch.stack(l_feats, dim=0)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, data_in: InContextSubnetInput) -> torch.Tensor:
        td = data_in.training_data
        ti = data_in.testing_inputs
        n_train = td.m_locs.shape[0]
        if n_train == 0:
            raise NotImplementedError(
                "InvariantTransformerInContextSubnet does not support "
                "num_train == 0.")

        # (num_test, num_train, NUM_FEAT) -> (num_test, num_train, d)
        x = self._invariant_transformation(td, ti)
        x = self.in_proj(x)

        if self.mask_type == "causal":
            attn_mask = torch.tril(
                torch.ones(n_train, n_train, dtype=torch.bool,
                           device=x.device))
        else:
            attn_mask = None

        for blk in self.blocks:
            x = blk(x, mask=attn_mask)

        # Average over embedding axis -> (num_test, num_train).
        x = x.mean(dim=-1)
        if self.mask_type == "causal":
            # Column n is the prediction conditioned on the first n training
            # pairs. Returned as a matrix; the caller decides what to do with it.
            return x
        # Non-causal: average over train axis -> (num_test,).
        return x.mean(dim=-1)

    def get_default_optimizer(self,
                              lr: float = 1e-5,
                              weight_decay: float = 1e-5,
                              beta_1: float = 0.95,
                              beta_2: float = 0.999):
        return torch.optim.Adam(self.parameters(),
                                lr=lr,
                                weight_decay=weight_decay,
                                betas=(beta_1, beta_2))
