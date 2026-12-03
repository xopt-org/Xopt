import torch
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform
from gpytorch.means import Mean
from gpytorch.priors import NormalPrior, Prior
from typing import List, Dict


class CustomMean(Mean):
    def __init__(
        self,
        model: torch.nn.Module,
        input_transformer: InputTransform,
        outcome_transformer: OutcomeTransform,
        fixed_model: bool = True,
    ):
        """
        Custom prior mean for a GP based on an arbitrary model.
        Torch model should contain a `forward` method that takes
        in a tensor of shape `b x n x d` and outputs a tensor of shape `b x n x 1`
        where `d` correponds to the number of variables in the input space (usually
        specified by VOCs) and `b` corresponds to the batch size. The
        input and output transformers are used to transform the inputs and
        outputs of the model to the space of the GP.

        Parameters
        ----------
        model : torch.nn.Module
            Representation of the model.
        input_transformer : InputTransform
            Module used to transform inputs in the GP.
        outcome_transformer : OutcomeTransform
            Module used to transform outcomes in the GP.
        fixed_model : bool, optional
            If true, the model is put in evaluation mode and gradient computation is deactivated.
            Note that, even if this is set to false, model inference will always happen in evaluation
            mode unless training mode is reactivated in the base model. Defaults to True.
        """
        super().__init__()
        self._model = model
        if fixed_model:
            self._model.eval()
            self._model.requires_grad_(False)
        self.input_transformer = input_transformer
        self.outcome_transformer = outcome_transformer

    @property
    def model(self) -> torch.nn.Module:
        """
        Get the model.

        Returns
        -------
        torch.nn.Module
            The model.
        """
        return self._model

    def get_transformer_states(self) -> List[Dict[str, Dict[str, bool]]]:
        """
        Get the states of the transformers.

        Returns
        -------
        List[Dict[str, Dict[str, bool]]]
            The states of the transformers.
        """
        states = [None, None]
        transformers = [self.input_transformer, self.outcome_transformer]
        for i, t in enumerate(transformers):
            if isinstance(t, torch.nn.Module):
                g = {}
                for name, param in t.named_parameters():
                    g[name] = param.requires_grad
                states[i] = {
                    "training": t.training,
                    "gradients": g,
                }
        return states

    def set_transformer_states(self, states: List[Dict[str, Dict[str, bool]]]):
        """
        Set the states of the transformers.

        Parameters
        ----------
        states : List[Dict[str, Dict[str, bool]]]
            The states of the transformers.
        """
        transformers = [self.input_transformer, self.outcome_transformer]
        for i, t in enumerate(transformers):
            if isinstance(t, torch.nn.Module):
                for name, param in t.named_parameters():
                    param.requires_grad = states[i]["gradients"][name]
                t.train(mode=states[i]["training"])

    def deactivate_transformer_gradients(self):
        """
        Deactivate the gradients of the transformers.
        """
        transformers = [self.input_transformer, self.outcome_transformer]
        for t in transformers:
            if isinstance(t, torch.nn.Module):
                t.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the custom mean function.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor.

        Returns
        -------
        torch.Tensor
            The output tensor.
        """
        # get initial transformer states
        transformer_states = self.get_transformer_states()

        # set model and transformers in eval mode
        # otherwise GP training will activate layers like Dropout, BatchNorm etc.
        # if this behavior is intended, training mode should be reactivated in the base model
        self.eval()

        # deactivate transformer gradients
        self.deactivate_transformer_gradients()

        # transform inputs to model space
        x_model = self.input_transformer.untransform(x)

        # evaluate model
        y_model = self._model(x_model)

        # transform outputs
        y = self.outcome_transformer(y_model)[0].squeeze(dim=0)

        # set transformers back to initial state
        self.set_transformer_states(transformer_states)

        return y


class LearnableAffineMean(Mean):
    """Wrap a scalar model with learnable affine input and output transforms.

    Computes ``output_scale * model(input_scale * x + input_offset) +
    output_offset`` in the model's original (unnormalized) coordinates.
    Input parameters have shape ``input_dim`` and are shared across batches;
    output parameters are scalars. Scales are unconstrained, so negative scales
    (reflections) are allowed.

    Parameters
    ----------
    model : torch.nn.Module
        Differentiable model mapping ``... x n x input_dim`` to ``... x n``
        or ``... x n x 1``. The wrapper returns ``... x n``.
    input_dim : int
        Number of input variables, in the order supplied to the model.
    input_scale_prior, output_scale_prior : Prior, optional
        Priors on the scales. Each defaults to ``NormalPrior(1.0, 0.1)``. Note
        that the scale factors are unitless.
    input_offset_prior, output_offset_prior : Prior, optional
        Priors on the offsets. Each defaults to ``NormalPrior(0.0, 1.0)``.
        Input priors may have per-dimension parameters. Offset prior widths
        should be chosen in the original input/output units.
    fixed_model : bool, optional
        Freeze the underlying model's parameters (default True), while retaining
        gradients through its inputs. False leaves its gradient flags unchanged.
        Affine parameters always start trainable at the identity transform.

    Notes
    -----
    Pass this wrapper via ``StandardModelConstructor.mean_modules`` and include
    its output name in ``trainable_mean_keys`` to fit the affine parameters
    alongside GP hyperparameters. Otherwise the constructor freezes the entire
    mean. Registered priors contribute to the GP marginal log likelihood.

    To specify independent input-offset priors for each dimension, pass vectors
    of means and standard deviations in model input order (``vocs.variable_names``
    when using the Xopt model constructor). For example, for two inputs::

        input_offset_prior = NormalPrior(
            loc=torch.tensor([0.0, 0.0]),
            scale=torch.tensor([0.1, 1.0]),
        )

    Pass this prior as ``input_offset_prior`` when constructing the wrapper.
    Both offsets are centered at zero, with standard deviations of 0.1 and 1.0
    in their respective original input units, not normalized GP units.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        input_dim: int,
        input_scale_prior: Prior | None = None,
        input_offset_prior: Prior | None = None,
        output_scale_prior: Prior | None = None,
        output_offset_prior: Prior | None = None,
        fixed_model: bool = True,
    ):
        super().__init__()
        if not isinstance(input_dim, int) or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")

        self.model = model
        if fixed_model:
            self.model.eval()
            self.model.requires_grad_(False)

        self.input_scale = torch.nn.Parameter(torch.ones(input_dim))
        self.input_offset = torch.nn.Parameter(torch.zeros(input_dim))
        self.output_scale = torch.nn.Parameter(torch.tensor(1.0))
        self.output_offset = torch.nn.Parameter(torch.tensor(0.0))

        for name, prior, loc, scale in (
            ("input_scale", input_scale_prior, 1.0, 0.1),
            ("input_offset", input_offset_prior, 0.0, 1.0),
            ("output_scale", output_scale_prior, 1.0, 0.1),
            ("output_offset", output_offset_prior, 0.0, 1.0),
        ):
            self.register_prior(
                f"{name}_prior",
                NormalPrior(loc, scale) if prior is None else prior,
                name,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.input_scale.numel():
            raise ValueError("The last input dimension must match input_dim")
        y = self.model(self.input_scale * x + self.input_offset)
        if y.shape == x.shape[:-1] + (1,):
            y = y.squeeze(-1)
        if y.shape != x.shape[:-1]:
            raise ValueError(
                "The wrapped model must return shape ... x n or ... x n x 1"
            )
        return self.output_scale * y + self.output_offset
