import numpy as np
from tqdm import tqdm

from cg_maps.cg_map_estimators.cg_map_estimator import CgMapEstimator
from cg_maps.cg_map_estimators.data_structures import CgMeas, CgMeasCapacity, _round_locs
from cg_maps.cg_meas_generators import CgMeasGenerator


def obtain_mc_cg_map_estimation_error(
    num_iter: int,
    cg_meas_generator: CgMeasGenerator,
    l_estimators: list[CgMapEstimator],
    num_meas_train,
    num_meas_test: int,
    metric: str = "mae",
    f_gain=None,
    max_drawing_attempts_per_iter: int = 20,
) -> dict[str, np.ndarray]:
    """Estimates the channel-gain map estimation error via Monte Carlo.

    At each iteration, a CgMeas is generated and split into training and testing
    sets. Each estimator is fitted on the training set and evaluated on the
    test set. Errors are averaged across test measurements within each iteration
    and then averaged across iterations (for MAE) or averaged as MSE and
    square-rooted at the end (for RMSE).

    Args:
        num_iter: Number of Monte Carlo iterations.
        cg_meas_generator: A CgMeasGenerator whose generate() method produces a
            CgMeas object at each call.
        l_estimators: List of CgMapEstimator objects to evaluate.
        num_meas_train: Passed to CgMeas.split. Int in [1, num_meas] or float in
            [0.0, 1.0).
        num_meas_test: Number of test measurements where the error is evaluated.
        metric: "mae" (default) or "rmse".
        f_gain: Optional callable applied elementwise to both predicted and
            measured dB gains before computing the error. The callable must
            accept a numpy array and return either a numpy array of the same
            shape or a scalar. For example, setting
            ``f_gain=channel.dbgain_to_capacity`` yields the metric in
            capacity units. If None (default), no transformation is applied
            and the metric is in dB.
        
    Returns:
        dict with keys and values:            
            - "metric": np.ndarray of shape (len(l_estimators),) with the estimated metric for
        each estimator.
    """

    def draw_train_test_data():
        for _ in range(max_drawing_attempts_per_iter):
            cg_meas = cg_meas_generator.generate()
            if cg_meas.num_meas < num_meas_train + num_meas_test:
                continue
            train, test = cg_meas.split(num_meas_train,
                                        max_test_split=num_meas_test)
            if train.num_meas == num_meas_train and (
                    num_meas_test is None or test.num_meas == num_meas_test):
                return train, test
        raise ValueError(
            f"Could not draw a train/test split with num_meas_train={num_meas_train} and num_meas_test={num_meas_test} after {max_drawing_attempts_per_iter} attempts. Consider adjusting these parameters or increasing max_drawing_attempts_per_iter."
        )

    metric = metric.lower()
    if metric not in {"mae", "rmse"}:
        raise ValueError(f"metric must be 'mae' or 'rmse', got '{metric}'.")

    num_estimators = len(l_estimators)
    accum = np.zeros(num_estimators)

    for _ in tqdm(range(num_iter)):

        train, test = draw_train_test_data()

        if test.num_meas == 0:
            raise ValueError(
                "No test measurements after split. Increase the total number "
                "of measurements in the CgMeasGenerator or decrease num_meas_train."
            )

        pt_1 = test.m_locs[:, :3]
        pt_2 = test.m_locs[:, 3:]

        for i, estimator in enumerate(l_estimators):
            channel = estimator.estimate(train)
            v_pred = np.asarray(channel.dbgain(pt_1, pt_2))
            v_true = np.asarray(test.v_meas)
            if f_gain is not None:
                v_pred = np.asarray(f_gain(v_pred))
                v_true = np.asarray(f_gain(v_true))
            v_err = v_pred - v_true

            if metric == "mae":
                accum[i] += np.mean(np.abs(v_err))
            else:
                accum[i] += np.mean(v_err**2)

    accum /= num_iter
    if metric == "rmse":
        accum = np.sqrt(accum)
    return {"metric": accum}


def obtain_mc_cg_map_estimation_error_vs_num_meas_train(
    num_iter: int,
    cg_meas_generator: CgMeasGenerator,
    l_estimators: list[CgMapEstimator],
    v_num_meas_train: np.ndarray | list[int],
    num_meas_test: int,
    metric: str = "mae",
    f_gain=None,
):
    """
    For a description of the arguments, see `obtain_mc_cg_map_estimation_error`.
    The additional argument `v_num_meas_train` is a list or 1D numpy array with the
    values of `num_meas_train` to evaluate. 
    
    Runs `obtain_mc_cg_map_estimation_error` for each value of `num_meas_train`
    in `v_num_meas_train` and returns a dict with keys and values:
    
        - "v_num_meas_train": np.ndarray of shape (len(v_num_meas_train),) with
          the values in `v_num_meas_train`.
        
        - "l_estimator_metric": list of dicts (one per estimator) with keys and
          values:
        
            - "estimator": the estimator object.
            
            - "metric": np.ndarray of shape (len(v_num_meas_train),) with the
              estimated metric for each value in `v_num_meas_train`.
    """
    l_estimator_metric = [{
        "estimator": est,
        "metric": np.full(len(v_num_meas_train), np.nan)
    } for est in l_estimators]

    for j, num_meas_train in enumerate(v_num_meas_train):
        print(f"Estimating the error with num_meas_train: {num_meas_train}")
        result = obtain_mc_cg_map_estimation_error(
            num_iter=num_iter,
            cg_meas_generator=cg_meas_generator,
            l_estimators=l_estimators,
            num_meas_train=num_meas_train,
            num_meas_test=num_meas_test,
            metric=metric,
            f_gain=f_gain,
        )
        for i, est_dict in enumerate(l_estimator_metric):
            est_dict["metric"][j] = result["metric"][i]

    return {
        "v_num_meas_train": np.asarray(v_num_meas_train),
        "l_estimator_metric": l_estimator_metric,
    }


# ---------------------------------------------------------------------------
# Channel matrix estimation error
# ---------------------------------------------------------------------------


def obtain_mc_channel_matrix_estimation_error(
    num_iter: int,
    cg_meas_generator: CgMeasGenerator,
    l_estimators: list[CgMapEstimator],
    num_terminals: int,
    frac_obs_links: float,
    f_gain=None,
    max_drawing_attempts_per_iter: int = 20,
) -> dict[str, np.ndarray]:
    """Monte Carlo evaluation of channel-matrix completion error.

    Models an ad-hoc network in which only a fraction of the pairwise links
    among `num_terminals` terminals are observed. At each iteration:

    1. A CgMeas is drawn from `cg_meas_generator` and reduced to the
       measurements between `num_terminals` randomly selected terminals via
       `CgMeas.subsample_terminals`.
    2. The remaining measurements are split into observed (C1, with fraction
       `frac_obs_links`) and unobserved (C2) links.
    3. Each estimator is fitted on C1 and predicts the gains at C2.m_locs.
    4. The per-estimator NMAE is accumulated as
           numerator   += sum(|v_est - C2.v_meas|)
           denominator += sum(|C1.v_meas|) + sum(|C2.v_meas|)
       across iterations, and reported at the end as numerator / denominator.

    Note: the metric pools numerator and denominator across iterations
    (rather than averaging per-iteration ratios) to be robust to iterations
    with very few unobserved links.

    Args:
        num_iter: Number of Monte Carlo iterations.
        cg_meas_generator: CgMeasGenerator producing a CgMeas per call.
        l_estimators: list of CgMapEstimator objects to evaluate.
        num_terminals: number of terminal locations retained per iteration.
        frac_obs_links: float in (0, 1), fraction of links used as
            observations (passed as `train_split` to `CgMeas.split`).
        f_gain: Optional callable applied elementwise to both predicted and
            measured dB gains before computing the error. See
            `obtain_mc_cg_map_estimation_error` for details.
        max_drawing_attempts_per_iter: max retries per iteration to draw a
            CgMeas with enough terminals and a non-empty C1/C2 split.

    Returns:
        dict with key "metric": np.ndarray of shape (len(l_estimators),) with
        the per-estimator NMAE.
    """

    if not (0.0 < frac_obs_links < 1.0):
        raise ValueError(
            f"frac_obs_links must be in (0, 1), got {frac_obs_links}.")

    def draw_obs_unobs():
        for _ in range(max_drawing_attempts_per_iter):
            cg_meas = cg_meas_generator.generate()
            if cg_meas.num_terminal_locs < num_terminals:
                continue
            sub = cg_meas.subsample_terminals(num_terminals)
            if sub.num_meas < 2:
                continue
            C1, C2 = sub.split(frac_obs_links)
            if C1.num_meas >= 1 and C2.num_meas >= 1:
                return C1, C2
        raise ValueError(
            f"Could not draw a valid (C1, C2) split with num_terminals="
            f"{num_terminals} and frac_obs_links={frac_obs_links} after "
            f"{max_drawing_attempts_per_iter} attempts.")

    num_estimators = len(l_estimators)
    v_num = np.zeros(num_estimators)
    v_den = np.zeros(num_estimators)

    for _ in tqdm(range(num_iter)):
        C1, C2 = draw_obs_unobs()
        pt_1 = C2.m_locs[:, :3]
        pt_2 = C2.m_locs[:, 3:]

        v_true_test = np.asarray(C2.v_meas)
        v_true_train = np.asarray(C1.v_meas)
        if f_gain is not None:
            v_true_test = np.asarray(f_gain(v_true_test))
            v_true_train = np.asarray(f_gain(v_true_train))
        den_iter = np.sum(np.abs(v_true_train)) + np.sum(np.abs(v_true_test))

        for ind_estimator, estimator in enumerate(l_estimators):
            channel = estimator.estimate(C1)
            v_est = np.asarray(channel.dbgain(pt_1, pt_2))
            if f_gain is not None:
                v_est = np.asarray(f_gain(v_est))
            v_num[ind_estimator] += np.sum(np.abs(v_est - v_true_test))
            v_den[ind_estimator] += den_iter

    return {"metric": v_num / v_den}


def obtain_mc_channel_matrix_estimation_error_vs_num_terminals(
    num_iter: int,
    cg_meas_generator: CgMeasGenerator,
    l_estimators: list[CgMapEstimator],
    v_num_terminals,
    frac_obs_links: float,
    f_gain=None,
    max_drawing_attempts_per_iter: int = 20,
):
    """Runs `obtain_mc_channel_matrix_estimation_error` for each value of
    `num_terminals` in `v_num_terminals`.

    Returns:
        dict with keys:
            - "v_num_terminals": np.ndarray of the input values.
            - "l_estimator_metric": list of dicts (one per estimator) with
              keys "estimator" and "metric" (np.ndarray of shape
              (len(v_num_terminals),)).
    """
    l_estimator_metric = [{
        "estimator": est,
        "metric": np.full(len(v_num_terminals), np.nan)
    } for est in l_estimators]

    for ind_num_terminals, num_terminals in enumerate(v_num_terminals):
        print(f"Estimating the error with num_terminals: {num_terminals}")
        result = obtain_mc_channel_matrix_estimation_error(
            num_iter=num_iter,
            cg_meas_generator=cg_meas_generator,
            l_estimators=l_estimators,
            num_terminals=int(num_terminals),
            frac_obs_links=frac_obs_links,
            f_gain=f_gain,
            max_drawing_attempts_per_iter=max_drawing_attempts_per_iter,
        )
        for ind_estimator, est_dict in enumerate(l_estimator_metric):
            est_dict["metric"][ind_num_terminals] = result["metric"][
                ind_estimator]

    return {
        "v_num_terminals": np.asarray(v_num_terminals),
        "l_estimator_metric": l_estimator_metric,
    }


# ---------------------------------------------------------------------------
# Cluster-head selection
# ---------------------------------------------------------------------------
def count_num_terminals_above_capacity(cg_meas_cap: CgMeasCapacity, v_loc,
                                       min_capacity: float) -> int:
    """Number of terminals N such that the capacity between `v_loc` and N is
    at least `min_capacity` according to `cg_meas_cap`. Pairs absent from
    `cg_meas_cap.m_locs` implicitly contribute 0 capacity (they are not
    counted).
    """
    v_loc_round = _round_locs(np.asarray(v_loc).reshape(1, 3))[0]
    m_pt1 = _round_locs(cg_meas_cap.m_locs[:, :3])
    m_pt2 = _round_locs(cg_meas_cap.m_locs[:, 3:])
    v_match = (np.all(m_pt1 == v_loc_round, axis=1)
               | np.all(m_pt2 == v_loc_round, axis=1))
    v_capacity_loc = np.asarray(cg_meas_cap.v_capacity)[v_match]
    return int(np.sum(v_capacity_loc >= min_capacity))


def find_terminal_with_max_num_terminals_above_capacity(
        cg_meas_cap: CgMeasCapacity, min_capacity: float) -> np.ndarray:
    """Returns the (3,) location of the terminal that maximizes the count
    returned by `count_num_terminals_above_capacity`. Ties are broken
    uniformly at random.
    """
    m_terms = cg_meas_cap.m_terminal_locs
    v_counts = np.array([
        count_num_terminals_above_capacity(cg_meas_cap, v_loc, min_capacity)
        for v_loc in m_terms
    ])
    v_best = np.flatnonzero(v_counts == v_counts.max())
    return m_terms[np.random.choice(v_best)]


def obtain_mc_cluster_head_quality(
    num_iter: int,
    cg_meas_generator: CgMeasGenerator,
    l_estimators: list[CgMapEstimator],
    num_terminals: int,
    frac_obs_links: float,
    f_gain_to_capacity,
    l_min_capacity,
    max_drawing_attempts_per_iter: int = 20,
):
    """Monte Carlo evaluation of cluster-head selection quality.

    At each iteration:
      1. Draw a CgMeas, restrict to `num_terminals` random terminals (C),
         split into observed (C1, fraction `frac_obs_links`) and unobserved
         (C2) links.
      2. Build the *true* capacity-domain measurement set
         C_true_cap = capacity(C1 ∪ C2).
      3. For each estimator: fit on C1, predict at C2.m_locs to get
         C2_est in dB. Build C_est = C1 ∪ C2_est, then C_est_cap.
      4. For each value `min_capacity` in `l_min_capacity`:
         - H_est    = best cluster head according to C_est_cap.
         - quality  = number of nodes whose *true* capacity to H_est is at
                      least `min_capacity` (computed on C_true_cap).
         - oracle   = same but using H_oracle picked from C_true_cap.

    Returns:
        {
            "v_min_capacity": np.ndarray (len(l_min_capacity),),
            "l_estimator_metric": list of dicts (one per estimator) with
                "estimator", "metric" (mean quality, shape (K,)),
                "metric_normalized" (= metric / oracle, NaN where oracle==0),
            "oracle": np.ndarray (K,) with mean oracle quality,
        }
    """
    if not (0.0 < frac_obs_links < 1.0):
        raise ValueError(
            f"frac_obs_links must be in (0, 1), got {frac_obs_links}.")

    v_min_capacity = np.asarray(l_min_capacity, dtype=float)
    num_min_cap = v_min_capacity.shape[0]
    num_estimators = len(l_estimators)

    def draw_obs_unobs():
        for _ in range(max_drawing_attempts_per_iter):
            cg_meas = cg_meas_generator.generate()
            if cg_meas.num_terminal_locs < num_terminals:
                continue
            sub = cg_meas.subsample_terminals(num_terminals)
            if sub.num_meas < 2:
                continue
            C1, C2 = sub.split(frac_obs_links)
            if C1.num_meas >= 1 and C2.num_meas >= 1:
                return C1, C2
        raise ValueError(
            f"Could not draw a valid (C1, C2) split with num_terminals="
            f"{num_terminals} and frac_obs_links={frac_obs_links} after "
            f"{max_drawing_attempts_per_iter} attempts.")

    accum_quality = np.zeros((num_estimators, num_min_cap))
    accum_oracle = np.zeros(num_min_cap)

    for _ in tqdm(range(num_iter)):
        C1, C2 = draw_obs_unobs()
        C_true = CgMeas.concat([C1, C2])
        C_true_cap = CgMeasCapacity.from_cg_meas(C_true, f_gain_to_capacity)

        for ind_min_cap, min_cap in enumerate(v_min_capacity):
            v_H_oracle = find_terminal_with_max_num_terminals_above_capacity(
                C_true_cap, min_cap)
            accum_oracle[ind_min_cap] += count_num_terminals_above_capacity(
                C_true_cap, v_H_oracle, min_cap)

        pt_1 = C2.m_locs[:, :3]
        pt_2 = C2.m_locs[:, 3:]
        for ind_estimator, estimator in enumerate(l_estimators):
            channel = estimator.estimate(C1)
            v_est_dbgain = np.asarray(channel.dbgain(pt_1, pt_2))
            C2_est = CgMeas(m_locs=C2.m_locs, v_meas=v_est_dbgain)
            C_est_cap = CgMeasCapacity.from_cg_meas(
                CgMeas.concat([C1, C2_est]), f_gain_to_capacity)

            for ind_min_cap, min_cap in enumerate(v_min_capacity):
                v_H_est = find_terminal_with_max_num_terminals_above_capacity(
                    C_est_cap, min_cap)
                accum_quality[
                    ind_estimator,
                    ind_min_cap] += count_num_terminals_above_capacity(
                        C_true_cap, v_H_est, min_cap)

    metric = accum_quality / num_iter
    oracle = accum_oracle / num_iter
    with np.errstate(divide="ignore", invalid="ignore"):
        metric_normalized = np.where(oracle[None, :] > 0,
                                     metric / oracle[None, :], np.nan)

    l_estimator_metric = [{
        "estimator":
        est,
        "metric":
        metric[ind_estimator],
        "metric_normalized":
        metric_normalized[ind_estimator],
    } for ind_estimator, est in enumerate(l_estimators)]

    return {
        "v_min_capacity": v_min_capacity,
        "l_estimator_metric": l_estimator_metric,
        "oracle": oracle,
    }
