from typing import List

import numpy as np
from torch import nn
from torch.utils.data import Dataset

import torch
from cg_maps.cg_map_estimators.metalearning.aug_cg_meas import AugCgMeas
from gsim.include.neural_net import NeuralNet
from gsim.include.neural_net.defs import LossFunType, OutputType
from gsim.include.neural_net.neural_net import TrainingHistory


class NormalizedPredictor:
    """
    This predictor takes normalized input data + features and returns normalized
    predictions. 
    """

    def get_prediction(self,
                       data_in: AugCgMeas,
                       inference: bool = True) -> np.ndarray:
        """
        Args:
            data_in: AugCgMeas object containing the measurement locations and
            (possibly) additional features; all normalized. data_in.v_meas is
            None in this case.
            inference: if True (default), return a single prediction per test
            input -- the typical inference mode. If False, the predictor is free
            to return additional auxiliary outputs (e.g. one prediction per
            prefix of the training set in causal in-context models) for use by
            a training loss.

        Returns:
            np.ndarray of shape (num_meas,) when inference=True. Predictors that
            support training-time auxiliary outputs may return a tensor of shape
            (num_meas, ...) when inference=False; the consuming loss must then
            handle the extra axes.
        """
        raise NotImplementedError

    def to_device(self, device, non_blocking=False):
        # If the predictor has any tensors, move them to the specified device.
        # This is a placeholder implementation and should be overridden by
        # subclasses if they contain tensors.
        return self


class UnnormalizedPredictor:
    """
    This predictor takes unnormalized input data + features and returns unnormalized
    predictions. 
    """

    def get_prediction(self,
                       data_in: AugCgMeas,
                       inference: bool = True) -> np.ndarray:
        """
        Args:
            data_in: AugCgMeas object containing the measurement locations and
            (possibly) additional features, all unnormalized. data_in.v_meas is
            None in this case.
            
        Returns:
            np.ndarray of shape (num_meas,) containing the predicted channel
            gains for the data_in measurement locations, all unnormalized.
        """
        raise NotImplementedError


class RawPredictor:
    """
    This predictor takes unnormalized input data without features and returns
    unnormalized predictions. 
    """

    def get_prediction(self, m_terminal_locs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            m_terminal_locs: np.ndarray of shape (num_meas, 6) containing the
            locations of the terminals.
            
        Returns:
            np.ndarray of shape (num_meas,) containing the predicted channel
            gains.
        """
        raise NotImplementedError


class Metanetwork(NeuralNet):
    """ 
    Metanetwork (MAML, Cavia, Reptile, etc). 
    
    Applies a metalearning algorithm to metatrain a neural network
    `self.subnet`. 
    
    It handles data adaptation and normalization. 
    """

    def __init__(self, name: str | None = None, **kwargs):

        self.name = name

        super().__init__(**kwargs)

        def f_square_loss(tup_pred, tup_target):
            return torch.stack(
                [torch.mean((p - t)**2) for p, t in zip(tup_pred, tup_target)])

        self.f_loss = f_square_loss

    def collate_fn(self, l_batch: List[AugCgMeas]
                   | List[tuple[AugCgMeas, AugCgMeas]], no_targets):
        """
        Args:
            `l_batch` is a list of batch_size elements. If `no_targets` is True,
            then `l_batch` is a list of AugCgMeas objects. If `no_targets` is
            False, then `l_batch` is a list of tuples of the form (train_obj,
            test_obj), where train_obj and test_obj are AugCgMeas objects. 
        
        Returns:
            If `no_targets` is True, returns `l_batch` as is. 
            
            If `no_targets` is False, splits each element of `l_batch` into
            train and test, and returns two lists: `l_train` and `l_test`, where
            `l_train[i]` is the train_obj of the i-th element of `l_batch` and
            `l_test[i]` is the test_obj of the i-th element of `l_batch`.
        """

        if no_targets:
            return l_batch
        else:
            l_train = [item[0] for item in l_batch]
            l_test = [item[1] for item in l_batch]
            return l_train, l_test

    def uncollate_fn(self, l_batches: list[OutputType]) -> list[OutputType]:
        return sum(l_batches, [])  # flatten list of lists

    def fit(self, dataset: Dataset, f_loss: LossFunType, *args,
            **kwargs) -> TrainingHistory:
        """
        Args: 
            `f_loss` is a function that takes a vector of predictions and a
            vector of targets, and returns a vector of losses.
        
        """

        def f_metaloss(predictor_batch: list[NormalizedPredictor],
                       test_data_batch: list[AugCgMeas]) -> torch.Tensor:
            l_input_target_pairs = [
                test_task.get_features_and_targets()
                for test_task in test_data_batch
            ]
            return torch.stack([
                torch.mean(
                    f_loss(predictor.get_prediction(data_in, inference=False),
                           data_targets.v_meas))
                for predictor, (
                    data_in,
                    data_targets) in zip(predictor_batch, l_input_target_pairs)
            ])

        return super().fit(dataset=dataset,
                           f_loss=f_metaloss,
                           *args,
                           no_targets=True,
                           **kwargs)


########################################################
## Cavia Metanetwork
########################################################
class CaviaSubnet(nn.Module):
    """ 
    Abstract class for the Cavia subnet.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def get_context_shape(self):
        raise NotImplementedError(
            "get_context_shape method must be implemented by CaviaSubnet subclasses."
        )

    def forward(self, cg_meas: AugCgMeas,
                t_context_pars: torch.Tensor) -> torch.Tensor:
        """
        Args:
            - cg_meas: AugCgMeas object containing the normalized input features
              of `num_meas` measurements for one task (environment).
              cg_meas.v_meas is None in this case.
              
            - t_context_pars: torch.Tensor  of shape self.get_context_shape()
              containing the context parameters. 
              
        Returns:
            - t_pred: torch.Tensor of shape (num_meas,) containing the
              (normalized) predictions. 
        
        """

        raise NotImplementedError(
            "This is a placeholder for the forward method of CaviaSubnet. The actual implementation will depend on the specific architecture of the subnet and how it interacts with the context parameters."
        )


class CaviaMetanetwork(Metanetwork):
    """ Cavia metanetwork for channel gain estimation. 

        This class contains the code that is specific to CAVIA, which is
        essentially a special form of context adaptation.     
    """

    def __init__(self,
                 subnet: CaviaSubnet,
                 context_adapt_rate,
                 f_loss,
                 num_adaptation_steps: int = 1,
                 **kwargs):

        self.context_shape = subnet.get_context_shape()
        self.context_adapt_rate = context_adapt_rate
        self.num_adaptation_steps = num_adaptation_steps
        super().__init__(**kwargs)
        self.subnet = subnet
        self.t_context_pars = torch.zeros(self.context_shape,
                                          requires_grad=True,
                                          device=self.device_type)
        self.f_loss = f_loss
        self.initialize()

        # self.subnet.to(self.device_type)

    def reset_context(self):
        """
        Resets the context parameters of self.context_shape shape to zeros.
        """
        self.t_context_pars = torch.zeros(self.context_shape,
                                          requires_grad=True,
                                          device=self.device_type)

    def do_context_adaptation(self,
                              data_train: AugCgMeas,
                              context_adapt_rate: float,
                              return_gradient=False):
        """ Perform ``self.num_adaptation_steps`` steps of context adaptation using the given context adaptation rate.
        Args:
            cg_meas_train: AugCgMeas object containing the training measurements for one task (environment).
            context_adapt_rate: float, context adaptation rate to use for each step.
            return_gradient: bool, if True, returns the norm of the gradient at the last step.
        Returns:
            gradient_norm: float, norm of the gradient at the last step if return_gradient is True.
        """

        self.reset_context()
        data_input, data_targets = data_train.get_features_and_targets()
        with torch.enable_grad():
            for _ in range(self.num_adaptation_steps):
                v_pred = self.subnet.forward(data_input, self.t_context_pars)

                loss = self.f_loss(v_pred, data_targets.v_meas)

                grad = torch.autograd.grad(torch.mean(loss),
                                           self.t_context_pars,
                                           create_graph=True)[0]

                self.t_context_pars = self.t_context_pars - context_adapt_rate * grad

        if return_gradient:
            return torch.norm(grad, p="fro")

    def forward(self,
                l_input_batch: list[AugCgMeas],
                return_gradient=False) -> list[NormalizedPredictor]:
        """ Forward pass for a batch of tasks (environments).
        
        For each task, this method performs context adaptation and returns the corresponding predictor.
        """

        l_output_batch = []
        for input in l_input_batch:

            self.do_context_adaptation(input, self.context_adapt_rate)

            predictor = NormalizedPredictor()

            def _get_prediction(data_in,
                                inference=True,
                                context_pars=self.t_context_pars):
                # In principle, we should use self.subnet.predict. However, that
                # method cannot take two arguments (data_in and context_pars).
                data_in = data_in.to_device(self.device_type)
                return self.subnet.forward(data_in, context_pars)

            predictor.get_prediction = _get_prediction

            l_output_batch.append(predictor)

        return l_output_batch


########################################################
## In-context Metanetwork
########################################################


class InContextSubnetInput:

    def __init__(self, training_data: AugCgMeas, testing_inputs: AugCgMeas):
        self.training_data = training_data
        self.testing_inputs = testing_inputs

    def to_device(self, device, non_blocking=False):
        return InContextSubnetInput(
            training_data=self.training_data.to_device(device, non_blocking),
            testing_inputs=self.testing_inputs.to_device(device, non_blocking),
        )


class InContextSubnet(nn.Module):

    def forward(self, data_in: InContextSubnetInput) -> torch.Tensor:
        """
        Args:
            data_in: InContextSubnetInput with training_data (AugCgMeas with
            v_meas set) and testing_inputs (AugCgMeas with v_meas == None).

        Returns:
            1D tensor of shape (testing_inputs.num_meas,) with predictions.
        """
        raise NotImplementedError


class InContextMetanetwork(Metanetwork):

    def __init__(self,
                 subnet: InContextSubnet,
                 max_testing_inputs: int | None = 50,
                 **kwargs):
        """
        `max_testing_inputs`: at inference time, the testing inputs are split
            into chunks of at most this many points and forwarded one chunk at
            a time, then concatenated. Avoids OOM / hangs when forward is
            called with many test points (e.g. when plotting a full map). Set
            to None to disable chunking. Has no effect during training.
        """
        super().__init__(**kwargs)
        self.subnet = subnet
        self.max_testing_inputs = max_testing_inputs
        self.initialize()

    @staticmethod
    def chunk_forward(sub_in: InContextSubnetInput, subnet: InContextSubnet,
                      max_testing_inputs: int) -> torch.Tensor:
        """
        Forwards `sub_in` through `subnet` by splitting `sub_in.testing_inputs`
        into chunks of at most `max_testing_inputs` points. The training data
        is shared across chunks. Outputs are concatenated along dim 0.

        Each test point's output row is independent of the others given the
        same training data, so this is equivalent to a single forward pass on
        the full testing_inputs (modulo numerical noise).
        """
        num_test = sub_in.testing_inputs.num_meas
        if max_testing_inputs is None or num_test <= max_testing_inputs:
            return subnet(sub_in)

        l_out = []
        for ind_start in range(0, num_test, max_testing_inputs):
            ind_end = min(ind_start + max_testing_inputs, num_test)
            chunk_sub_in = InContextSubnetInput(
                training_data=sub_in.training_data,
                testing_inputs=sub_in.testing_inputs[ind_start:ind_end],
            )
            l_out.append(subnet(chunk_sub_in))
        return torch.cat(l_out, dim=0)

    def forward(self, l_batch: List[AugCgMeas]) -> List[NormalizedPredictor]:
        l_output_batch = []
        for cg_meas_train in l_batch:

            predictor = NormalizedPredictor()

            def _get_prediction(data_in,
                                inference=True,
                                training_data=cg_meas_train,
                                device=self.device_type):
                sub_in = InContextSubnetInput(
                    training_data=training_data,
                    testing_inputs=data_in,
                ).to_device(device)
                if inference:
                    with torch.no_grad():
                        if self.max_testing_inputs is not None:
                            out = self.chunk_forward(sub_in, self.subnet,
                                                     self.max_testing_inputs)
                        else:
                            out = self.subnet(sub_in)
                else:
                    out = self.subnet(sub_in)
                # Causal in-context subnets return a (num_test, num_train)
                # matrix -- one prediction per training-set prefix. At inference
                # time, the relevant prediction is the last column (all
                # training pairs visible).
                if inference and out.dim() == 2:
                    out = out[:, -1]
                return out

            predictor.get_prediction = _get_prediction
            l_output_batch.append(predictor)

        return l_output_batch
