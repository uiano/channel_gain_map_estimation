from collections.abc import Callable
import os

import numpy as np
import torch

from cg_maps.cg_map_estimators.cg_map_estimator import CgMapEstimator
from cg_maps.cg_map_estimators.measurement_collection import collect_cg_meas
from cg_maps.cg_map_estimators.metalearning.cavia_subnetworks import ImaiCaviaSubnet
from cg_maps.cg_map_estimators.metalearning.data_processing import CgMeasAdapter, CgMeasNormalizer
from cg_maps.cg_map_estimators.metalearning.in_context_subnetworks import CNPInContextSubnet, InvariantTransformerInContextSubnet
from cg_maps.cg_map_estimators.metalearning.metalearning_cg_map_estimator import MetalearningCgMapEstimator
from cg_maps.cg_map_estimators.metalearning.metanetworks import CaviaMetanetwork, InContextMetanetwork
from cg_maps.cg_map_estimators.nn_cg_map_estimators import NNCgMapEstimator
from cg_maps.cg_map_estimators.regularized_cg_map_estimators import L1CgMapEstimator, TVCgMapEstimator, TikhonovCgMapEstimator
from cg_maps.cg_meas_generators import CgMeasGeneratorFromCgMapGenerator, RTCgMeasGenerator
from cg_maps.loc_pair_generators import AllCombinationsLocPairGenerator, TxRxLocPairGenerator
from cg_maps.simulators import obtain_mc_cg_map_estimation_error, obtain_mc_cg_map_estimation_error_vs_num_meas_train, obtain_mc_channel_matrix_estimation_error_vs_num_terminals, obtain_mc_cluster_head_quality
from channels.channel import Channel
from common.environment import UrbanEnvironmentGenerator
from common.grid import RectangularGrid3D
from common.transformers import AttnConf
from common.utilities import watt_to_dbW
from cg_maps.cg_map_generators import ChannelParameters, TomographicCgMapGenerator

import gsim
from gsim.gfigure import GFigure
from gsim_conf import data_folder

# Please make sure that gsim_conf.py defines a variable `data_folder` that
# points to the `rme_data` folder on OneDrive.

#dnn_folder = os.path.join(data_folder, "estimators", "cg_maps", "metanets")
dnn_folder = os.path.join(data_folder, "cg_maps", "estimators", "metanets")


def make_nn_folder(network_name, folder_name=None):
    return os.path.join(dnn_folder, network_name,
                        folder_name) if folder_name is not None else None


# Processed RT CgMeas data stored in binary format. 
processed_RT_cg_meas_output_path = os.path.join(
    data_folder, "cg_maps/processed_RT_data/RT_l_cg_meas_max_radius.h5")

v_test_RT_indices = np.array(
    [20, 75, 21, 81, 14, 0, 77, 48, 79, 54, 83, 52, 26, 38, 42, 61, 23])

d_regularization_pars = {
    "tikhonov": 300,
    "total_variation": 100,
    "l1": 130,
}

###########################################################################
# Utility functions for experiments
#
# The functions here should not contain experiment-specific parameters. Such
# functions should be placed inside the appropriate section of the ExperimentSet
# class below.
###########################################################################


def f_mae(pred, target, max_neg_inf_pred=-.2):
    mask = torch.isneginf(target)
    safe_target = torch.where(mask, pred, target)
    loss = torch.abs(pred - safe_target)
    return loss


###########################################################################
# Default parameters
#
# Do not change the parameters here, as they will affect multiple experiments.
#
###########################################################################

# Global parameters
default_area_len = [350, 350, 20]
default_grid_shape = [32, 32, 1]
default_z_val = 1.5
default_grid = RectangularGrid3D(area_len=default_area_len,
                                 num_pts=default_grid_shape)
default_channel_pars = ChannelParameters(freq_carrier=2.4e9,
                                         bandwidth=20e6,
                                         tx_dbpower=watt_to_dbW(0.3),
                                         noise_dbpower=-96)
default_channel_base = Channel(
    freq_carrier=default_channel_pars.freq_carrier,
    bandwidth=default_channel_pars.bandwidth,
    tx_dbpower=default_channel_pars.tx_dbpower,
    noise_dbpower=default_channel_pars.noise_dbpower,
)
default_all_comb_loc_gen_large = AllCombinationsLocPairGenerator(
    default_grid, num_terminals=50, z_val=default_z_val)


def make_default_fixed_size_urban_environment_generator(max_num_buildings):
    return UrbanEnvironmentGenerator(area_len=default_area_len,
                                     max_num_buildings=max_num_buildings,
                                     building_side_min_ratio=0.3,
                                     building_side_max_ratio=0.3,
                                     building_height_min_ratio=0.5,
                                     building_height_max_ratio=0.5,
                                     num_pts_slf_grid=default_grid_shape,
                                     absorption=1.0)


def make_default_fixed_size_buildings_meas_gen(
        max_num_buildings, loc_gen=default_all_comb_loc_gen_large):
    env_generator = make_default_fixed_size_urban_environment_generator(
        max_num_buildings=max_num_buildings)

    map_gen = TomographicCgMapGenerator(environment_generator=env_generator,
                                        channel_params=default_channel_pars)

    return CgMeasGeneratorFromCgMapGenerator(map_gen, loc_spec=loc_gen)


# default RT data generator
def make_default_RT_meas_gen(l_env_inds, show_info=False, **kwargs):
    test_RT_meas_gen = RTCgMeasGenerator(processed_RT_cg_meas_output_path,
                                         l_env_inds=l_env_inds,
                                         **kwargs)
    test_RT_meas_gen.set_grid(grid=default_grid)
    if show_info:
        test_RT_meas_gen.show_info()
    return test_RT_meas_gen


###########################################################################
# Metanet factories
#
# The default values of the hyperparameters of these networks are intended to
# work reasonably well on all the experiments. If a specific experiment requires
# a specific value of a hyperparameter, do not modify the values here; just pass
# the appropriate keyword argument to the corresponding function below and set
# the value in the experiment.
#
###########################################################################


def make_imai_cavia_metanet(
    *,
    network_name="IMAI-CAVIA",
    folder_name=None,
    num_workers=0,
    grid: RectangularGrid3D = default_grid,
    # Architectural hyperparameters:
    conv_out_channels: list = [8, 16, 16, 6],
    conv_kernels: list = [4, 4, 3, 3],
    conv_strides: list = [2, 2, 2, 2],
    conv_paddings: list = [1, 1, 1, 1],
    mlp_hidden_dims: list = [10, 10, 10, 3],
    # Adaptation hyperparameters:
    train_split: float = 300,
    max_test_split=15,
    context_adapt_rate: float = 1e-30,
    f_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = f_mae,
    num_adaptation_steps=1,
) -> CaviaMetanetwork:

    normalizer = CgMeasNormalizer(grid=grid)
    subnet = ImaiCaviaSubnet(
        grid=grid,
        conv_out_channels=conv_out_channels,
        conv_kernels=conv_kernels,
        conv_strides=conv_strides,
        conv_paddings=conv_paddings,
        mlp_hidden_dims=mlp_hidden_dims,
    )
    metanet = CaviaMetanetwork(
        name=network_name,
        nn_folder=make_nn_folder(network_name, folder_name),
        num_workers=num_workers,
        subnet=subnet,
        data_adapter=CgMeasAdapter(train_split=train_split,
                                   max_test_split=max_test_split),
        normalizer=normalizer,
        context_adapt_rate=context_adapt_rate,
        f_loss=f_loss,
        num_adaptation_steps=num_adaptation_steps)

    return metanet


def make_cnp_in_context_metanet(
    *,
    network_name="SIREN-CNP",
    folder_name=None,
    grid: RectangularGrid3D = default_grid,
    # Architectural hyperparameters:
    encoder_hidden_dim: int = 128,
    encoder_num_hidden_layers: int = 15,
    context_dim: int = 128,
    decoder_hidden_dim: int = 128,
    decoder_num_hidden_layers: int = 15,
    # Adaptation hyperparameters:
    train_split: float = 0.9,
    max_test_split: int | None = None,
) -> InContextMetanetwork:

    normalizer = CgMeasNormalizer(grid=grid)
    subnet = CNPInContextSubnet(
        encoder_hidden_dim=encoder_hidden_dim,
        encoder_num_hidden_layers=encoder_num_hidden_layers,
        context_dim=context_dim,
        decoder_hidden_dim=decoder_hidden_dim,
        decoder_num_hidden_layers=decoder_num_hidden_layers,
    )
    metanet = InContextMetanetwork(
        name=network_name,
        nn_folder=make_nn_folder(network_name, folder_name),
        subnet=subnet,
        data_adapter=CgMeasAdapter(train_split=train_split,
                                   max_test_split=max_test_split),
        normalizer=normalizer,
    )
    return metanet


def make_invariant_transformer_in_context_metanet(
    *,
    network_name="InvariantTransformer-InContext",
    folder_name=None,
    grid: RectangularGrid3D = default_grid,
    # Architectural hyperparameters:
    dim_embedding: int = 64,
    num_heads: int = 4,
    num_blocks: int = 4,
    mlp_expansion_factor: int = 4,
    dropout_prob: float = 0.0,
    mask_type: str = "no_mask",
    # Adaptation hyperparameters:
    train_split: float = 0.9,
    max_test_split: int | None = None,
) -> InContextMetanetwork:

    attn_conf = AttnConf(
        num_heads=num_heads,
        dim_embedding=dim_embedding,
        mlp_expansion_factor=mlp_expansion_factor,
        dropout_prob=dropout_prob,
        b_causal=False,
    )
    normalizer = CgMeasNormalizer(grid=grid)
    subnet = InvariantTransformerInContextSubnet(
        attn_conf=attn_conf,
        num_blocks=num_blocks,
        mask_type=mask_type,
    )
    metanet = InContextMetanetwork(
        name=network_name,
        nn_folder=make_nn_folder(network_name, folder_name),
        subnet=subnet,
        data_adapter=CgMeasAdapter(train_split=train_split,
                                   max_test_split=max_test_split),
        normalizer=normalizer,
    )
    return metanet


###########################################################################
# Compared networks
#
# These are specific configurations of the metanetworks defined above. Use the
# prefix `comp_` for the folder name.
#
# Call the factories above with different values of the hyperparameters in Sec.
# 2. Once you have identified a good configuration, write it as a function here.
# The idea is to have a small number of configurations in this section with
# those parameters that were seen to work well.
#
# Please take into account that changing the parameters here may require
# retraining or re-running some of the experiments.
#
############################################################################


def make_invariant_transformer_in_context_12_128_rt_causal_no_infs():
    return make_invariant_transformer_in_context_metanet(
        folder_name="com_12_128_rt_causal_no_infs",
        dim_embedding=128,
        train_split=600,
        max_test_split=15,
        num_heads=2,
        num_blocks=12,
        mask_type="causal",
    )


def make_small_invariant_transformer(folder_name):
    """
    This is a transformer used for experiments with tomographic data. 
    """
    return make_invariant_transformer_in_context_metanet(
        folder_name=folder_name,
        dim_embedding=128,
        train_split=600,
        max_test_split=15,
        num_heads=2,
        num_blocks=6,
        mask_type="causal",
    )


def make_cnp_in_context_metanet_rt_10_layers_256_dim():
    return make_cnp_in_context_metanet(
        folder_name="rt_10_layers_256_dim",
        train_split=300,
        max_test_split=15,
        # Architectural hyperparameters:
        encoder_hidden_dim=256,
        encoder_num_hidden_layers=5,
        context_dim=256,
        decoder_hidden_dim=256,
        decoder_num_hidden_layers=5,
    )


def make_imai_cnn_cavia_metanet_rt():
    return make_imai_cavia_metanet(
        folder_name="rt_1_step",
        num_workers=4,
        f_loss=f_mae,
        context_adapt_rate=7e-3,
        num_adaptation_steps=1,
        conv_out_channels=[32, 32, 64, 32],
        conv_kernels=[7, 5, 3, 3],
        conv_strides=[2, 2, 1, 1],
        conv_paddings=[1, 1, 1, 1],
    )


class ExperimentSet(gsim.AbstractExperimentSet):

    # Fig. 1 in the paper.
    @classmethod
    def experiment_3215(cls, l_args):
        """ Plot true and estimated tomographic maps"""
        l_G = []
        np.random.seed(4)
        torch.manual_seed(22)
        max_num_buildings = 12

        metanetwork = make_small_invariant_transformer(
            f"small-tomo-{max_num_buildings}_buildings")

        # Creating estimator
        meta_est = MetalearningCgMapEstimator(
            metanetwork=metanetwork, channel_params=default_channel_pars)

        # Environment generator
        env_generator = make_default_fixed_size_urban_environment_generator(
            max_num_buildings=max_num_buildings)
        # map generator
        map_gen = TomographicCgMapGenerator(
            environment_generator=env_generator,
            channel_params=default_channel_pars)

        # True channel
        ch = map_gen.generate()

        b_all_combinations = True
        # Location generator
        if b_all_combinations:
            loc_gen = AllCombinationsLocPairGenerator(
                default_grid,
                num_terminals=25,
                z_val=default_z_val,
            )
        else:
            loc_gen = TxRxLocPairGenerator(default_grid,
                                           num_tx=10,
                                           num_rx=20,
                                           z_val=default_z_val)

        # Generate measurements
        out = loc_gen.generate(return_locs=True)
        m_locs_pairs, m_tx_locs = out[0], out[1]
        print("m_locs_pairs.shape", m_locs_pairs.shape)
        cg_meas = collect_cg_meas(ch, m_locs_pairs)

        ch_map_est = meta_est.estimate(cg_meas)
        l_G = ch.compare_cg_map_with_estimate(default_grid,
                                              ch_map_est,
                                              num_tx_locs=4,
                                              distance_scatter_plot=False,
                                              figsize=(14, 14),
                                              transpose_subplots=True)

        l_G_updated = []
        for gfig in l_G:
            gfig.l_subplots[0].ylabel = ""
            gfig.l_subplots[-1].xlabel = "x [m]"
            gfig.l_subplots[0].add_curve(xaxis=m_tx_locs[:, 0],
                                         yaxis=m_tx_locs[:, 1],
                                         styles=['kx'])
            gfig.l_subplots[0].xlim = [default_grid.min_x, default_grid.max_x]
            gfig.l_subplots[0].ylim = [default_grid.min_y, default_grid.max_y]
            # Limiting z-axis
            for i in range(len(gfig.l_subplots)):
                gfig.l_subplots[i].zlim = [-250, -50]

            l_G_updated.append(gfig)

        l_G_updated[0].l_subplots[0].ylabel = "y [m]"
        l_G_updated[0].l_subplots[1].ylabel = "y [m]"

        # Concatenate in one figure (rows: 2, columns: 4)
        G = GFigure.concatenate(
            l_G_updated,
            num_subplot_rows=2,
            num_subplot_columns=4,
        )
        # Position of the colorbar
        G.global_color_bar_position = [0.9, 0.20, 0.03, 0.6]

        return G

    # Fig. 5: MAE vs. max. number of buildings in Tomographic channels

    @classmethod
    def experiment_4113(cls, l_args):
        """MAE vs. max. number of buildings for two MetalearningCgMapEstimators
        whose networks were trained in experiments 2411 (max 1 building) and
        2415 (max 12 buildings)."""
        np.random.seed(45)
        torch.manual_seed(46)

        l_estimator_num_max_buildings = [1, 2, 8, 12]

        l_estimators: list[CgMapEstimator] = []
        for n in l_estimator_num_max_buildings:
            metanet = make_small_invariant_transformer(
                f"small-tomo-{n}_buildings")
            metanet.name = f"Trained on max {n} buildings"
            l_estimators.append(
                MetalearningCgMapEstimator(
                    metanetwork=metanet, channel_params=default_channel_pars))

        v_max_num_buildings = [1, 2, 4, 8, 12, 16]
        m_mae = np.full((len(l_estimators), len(v_max_num_buildings)), np.nan)

        for ind_max_num_buildings, max_num_buildings in enumerate(
                v_max_num_buildings):
            print(f"Estimating the error with max_num_buildings: "
                  f"{max_num_buildings}")
            cg_meas_gen = make_default_fixed_size_buildings_meas_gen(
                max_num_buildings=max_num_buildings)
            result = obtain_mc_cg_map_estimation_error(
                num_iter=3000,
                cg_meas_generator=cg_meas_gen,
                l_estimators=l_estimators,
                num_meas_train=300,
                num_meas_test=30,
                metric="mae",
            )
            m_mae[:, ind_max_num_buildings] = result["metric"]

        G = GFigure(xlabel="Max. number of buildings",
                    ylabel="MAE (dB)",
                    legend_loc="upper left")
        for i, estimator in enumerate(l_estimators):
            G.add_curve(xaxis=v_max_num_buildings,
                        yaxis=m_mae[i],
                        legend=estimator.name)
        return [G]

    l_estimators: list[CgMapEstimator] = [
        TVCgMapEstimator(
            channel_params=default_channel_pars,
            grid=default_grid,
            regularization_val=d_regularization_pars["total_variation"],
        ),
        TikhonovCgMapEstimator(
            channel_params=default_channel_pars,
            grid=default_grid,
            regularization_val=d_regularization_pars["tikhonov"],
        ),
        L1CgMapEstimator(
            channel_params=default_channel_pars,
            grid=default_grid,
            regularization_val=d_regularization_pars["l1"],
        ),
        NNCgMapEstimator(num_neighbors=5),
        MetalearningCgMapEstimator(
            metanetwork=make_imai_cnn_cavia_metanet_rt(),
            channel_params=default_channel_pars),
        MetalearningCgMapEstimator(
            metanetwork=make_cnp_in_context_metanet_rt_10_layers_256_dim(),
            channel_params=default_channel_pars),
        MetalearningCgMapEstimator(
            metanetwork=
            make_invariant_transformer_in_context_12_128_rt_causal_no_infs(),
            channel_params=default_channel_pars),
    ]
    # Fig. 2: MAE vs No. of Measurements in RT channels
    @classmethod
    def experiment_4152(cls, l_args):
        """
        Mae of the channel gain.
        """
        np.random.seed(45)
        torch.manual_seed(46)

        test_RT_meas_gen = make_default_RT_meas_gen(v_test_RT_indices)

        results = obtain_mc_cg_map_estimation_error_vs_num_meas_train(
            num_iter=3, #3000,
            cg_meas_generator=test_RT_meas_gen,
            l_estimators=cls.l_estimators,
            v_num_meas_train=[1, 10, 100, 200, 400, 600],
            num_meas_test=30,
            metric="mae",
        )

        G = GFigure(xlim=[1, 600],
                    ylim=[6, 20],
                    xlabel="Number of measurements",
                    ylabel="MAE (dB)",
                    legend_loc="upper right")
        for est_result in results["l_estimator_metric"]:
            G.add_curve(xaxis=results["v_num_meas_train"],
                        yaxis=est_result["metric"],
                        legend=est_result["estimator"].name)

        return [G]

    ## Fig. 3: Capacity matrix NMAE vs number of terminals
    @classmethod
    def experiment_4221(cls, l_args):
        """NMAE of the reconstructed capacity matrix vs. the number of
        terminals, with a fixed fraction of observed links, for the
        NNCgMapEstimator on RT data."""
        np.random.seed(45)
        torch.manual_seed(46)

        test_RT_meas_gen = make_default_RT_meas_gen(v_test_RT_indices)

        results = obtain_mc_channel_matrix_estimation_error_vs_num_terminals(
            num_iter=300,
            cg_meas_generator=test_RT_meas_gen,
            l_estimators=cls.l_estimators,
            v_num_terminals=[5, 10, 20, 30, 40, 50, 60],
            frac_obs_links=0.5,
            f_gain=default_channel_base.dbgain_to_capacity,
            max_drawing_attempts_per_iter=500)

        G = GFigure(xlabel="Number of terminals",
                    ylabel="Capacity matrix NMAE",
                    legend_loc="upper right")
        for est_result in results["l_estimator_metric"]:
            G.add_curve(xaxis=results["v_num_terminals"],
                        yaxis=est_result["metric"],
                        legend=est_result["estimator"].name)
        return [G]

    # Fig. 4: Cluster head quality

    @classmethod
    def experiment_4321(cls, l_args):
        """Cluster-head quality vs. minimum capacity for the
        nearest-neighbor estimator and the oracle on RT data.

        Returns two figures:
          - the mean number of terminals whose true capacity to the selected
            cluster head is at least `min_capacity`, and
          - the same metric normalized by the oracle's mean (i.e. the
            fraction of the achievable cluster size that the estimator
            attains on average).
        """
        np.random.seed(45)
        torch.manual_seed(46)

        test_RT_meas_gen = make_default_RT_meas_gen(v_test_RT_indices)

        # Capacity in bits/s; default bandwidth is 20 MHz so practical values
        # span up to a few hundred Mbps.
        v_min_capacity = 1e6 * np.arange(60, 100, 2)

        results = obtain_mc_cluster_head_quality(
            num_iter=4000,
            cg_meas_generator=test_RT_meas_gen,
            l_estimators=cls.l_estimators,
            num_terminals=50,
            frac_obs_links=0.1,
            f_gain_to_capacity=default_channel_base.dbgain_to_capacity,
            l_min_capacity=v_min_capacity,
        )

        x_mbps = results["v_min_capacity"] / 1e6
        G_raw = GFigure(xlabel="Minimum capacity (Mbps)",
                        ylabel="Mean num. terminals above min capacity",
                        legend_loc="lower left")
        for est_result in results["l_estimator_metric"]:
            G_raw.add_curve(xaxis=x_mbps,
                            yaxis=est_result["metric"],
                            legend=est_result["estimator"].name)
        G_raw.add_curve(xaxis=x_mbps, yaxis=results["oracle"], legend="Oracle")

        G_norm = GFigure(xlabel="Minimum capacity (Mbps)",
                         ylabel="Cluster-head quality / oracle quality",
                         legend_loc="lower left")
        for est_result in results["l_estimator_metric"]:
            G_norm.add_curve(xaxis=x_mbps,
                             yaxis=est_result["metric_normalized"],
                             legend=est_result["estimator"].name)

        return [G_raw, G_norm]
