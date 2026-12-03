from unittest import TestCase

import pandas as pd
import pytest
import torch
from gpytorch import ExactMarginalLogLikelihood
from gpytorch.kernels import PeriodicKernel, ScaleKernel
from gpytorch.means import ConstantMean
from gpytorch.priors import NormalPrior

from xopt.generators.bayesian.expected_improvement import ExpectedImprovementGenerator
from xopt.generators.bayesian.models.prior_mean import LearnableAffineMean
from xopt.generators.bayesian.models.standard import StandardModelConstructor
from xopt.vocs import VOCS


class TestCustomConstructor(TestCase):
    def test_uniform_model_generation(self):
        my_vocs = VOCS(
            variables={"x": [0, 1]},
            objectives={"y": "MAXIMIZE"},
            constraints={"c": ["LESS_THAN", 0]},
        )

        # specify a periodic kernel for each output (objectives and constraints)
        covar_module = {
            "y": ScaleKernel(PeriodicKernel()),
            "c": ScaleKernel(PeriodicKernel()),
        }

        gp_constructor = StandardModelConstructor(covar_modules=covar_module)
        generator = ExpectedImprovementGenerator(
            vocs=my_vocs, gp_constructor=gp_constructor
        )

        # define training data to pass to the generator
        train_x = torch.tensor((0.2, 0.5, 0.6))
        train_y = 5.0 * torch.cos(2 * 3.14 * train_x + 0.25)
        train_c = 2.0 * torch.sin(2 * 3.14 * train_x + 0.25)

        training_data = pd.DataFrame(
            {"x": train_x.numpy(), "y": train_y.numpy(), "c": train_c}
        )

        generator.add_data(training_data)
        generator.train_model()

    def test_nonuniform_model_generation(self):
        my_vocs = VOCS(
            variables={"x": [0, 1]},
            objectives={"y": "MAXIMIZE"},
            constraints={"c": ["LESS_THAN", 0]},
        )

        # specify a periodic kernel for each output (objectives and constraints)
        covar_module = {"y": ScaleKernel(PeriodicKernel())}

        gp_constructor = StandardModelConstructor(covar_modules=covar_module)
        generator = ExpectedImprovementGenerator(
            vocs=my_vocs, gp_constructor=gp_constructor
        )

        # define training data to pass to the generator
        train_x = torch.tensor((0.2, 0.5, 0.6))
        train_y = 5.0 * torch.cos(2 * 3.14 * train_x + 0.25)
        train_c = 2.0 * torch.sin(2 * 3.14 * train_x + 0.25)

        training_data = pd.DataFrame(
            {"x": train_x.numpy(), "y": train_y.numpy(), "c": train_c}
        )

        generator.add_data(training_data)
        generator.train_model()

    def test_prior_mean(self):
        my_vocs = VOCS(
            variables={"x": [0, 1]},
            objectives={"y": "MAXIMIZE"},
            constraints={"c": ["LESS_THAN", 0]},
        )

        class ConstraintPrior(torch.nn.Module):
            def forward(self, X):
                return X.squeeze(dim=-1) ** 2

        gp_constructor = StandardModelConstructor(mean_modules={"c": ConstraintPrior()})
        generator = ExpectedImprovementGenerator(
            vocs=my_vocs, gp_constructor=gp_constructor
        )

        # define training data to pass to the generator
        train_x = torch.tensor((0.2, 0.5))
        train_y = 1.0 * torch.cos(2 * 3.14 * train_x + 0.25)
        train_c = train_x**2

        training_data = pd.DataFrame(
            {"x": train_x.numpy(), "y": train_y.numpy(), "c": train_c}
        )

        generator.add_data(training_data)
        generator.train_model()

    def test_trainable_prior_mean(self):
        my_vocs = VOCS(
            variables={"x": [0, 1]},
            objectives={"y": "MAXIMIZE"},
        )

        # test bad trainable_mean_keys
        with pytest.raises(ValueError):
            StandardModelConstructor(
                mean_modules={"y": ConstantMean()},
                trainable_mean_keys=["f"],
            )

        for trainable in [True, False]:
            if trainable:
                trainable_mean_keys = ["y"]
            else:
                trainable_mean_keys = []
            gp_constructor = StandardModelConstructor(
                mean_modules={"y": ConstantMean()},
                trainable_mean_keys=trainable_mean_keys,
            )
            generator = ExpectedImprovementGenerator(
                vocs=my_vocs, gp_constructor=gp_constructor
            )

            # define training data to pass to the generator
            train_x = torch.tensor((0.2, 0.5))
            train_y = 1.0 * torch.cos(2 * 3.14 * train_x + 0.25)
            generator.add_data(
                pd.DataFrame({"x": train_x.numpy(), "y": train_y.numpy()})
            )
            model = generator.train_model()

            # check for trainable parameters
            trainable_params_exist = False
            for param in model.models[0].mean_module.parameters():
                if param.requires_grad:
                    trainable_params_exist = True
            assert trainable_params_exist == trainable

    def test_prior_mean_eval_mode(self):
        my_vocs = VOCS(
            variables={"x": [0, 1]},
            objectives={"y": "MAXIMIZE"},
        )
        gp_constructor = StandardModelConstructor(mean_modules={"y": ConstantMean()})
        generator = ExpectedImprovementGenerator(
            vocs=my_vocs, gp_constructor=gp_constructor
        )

        # add some data to the model
        train_x = torch.tensor((0.2, 0.5))
        train_y = 1.0 * torch.cos(2 * 3.14 * train_x + 0.25)
        generator.add_data(pd.DataFrame({"x": train_x.numpy(), "y": train_y.numpy()}))
        model = generator.train_model()

        # overwrites eval mode of prior mean
        model.train()
        custom_mean = model.models[
            my_vocs.output_names.index(my_vocs.objective_names[0])
        ].mean_module
        assert custom_mean.training

        # calling the prior mean model should set it back to eval mode
        x = torch.tensor([[0.5]])
        _ = custom_mean(x)
        assert not custom_mean.training


class Parabola(torch.nn.Module):
    def __init__(self, keepdim=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.keepdim = keepdim

    def forward(self, x):
        return self.weight * x.square().sum(dim=-1, keepdim=self.keepdim)


@pytest.mark.parametrize("shape", [(5, 2), (1, 2), (3, 1, 2), (2, 3, 5, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_affine_mean_transforms_and_gradients(shape, keepdim):
    mean = LearnableAffineMean(Parabola(keepdim), input_dim=2).double()
    x = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.double).reshape(
        shape
    )
    x = (x / 10 + 0.1).requires_grad_()
    torch.testing.assert_close(mean(x), x.square().sum(-1))

    mean.initialize(
        input_scale=torch.tensor([1.2, -0.8]),
        input_offset=torch.tensor([0.3, -0.4]),
        output_scale=1.5,
        output_offset=-0.7,
    )
    expected = 1.5 * (x * mean.input_scale + mean.input_offset).square().sum(-1) - 0.7
    torch.testing.assert_close(mean(x), expected)
    mean(x).sum().backward()
    for name in ("input_scale", "input_offset", "output_scale", "output_offset"):
        parameter = getattr(mean, name)
        assert parameter.grad is not None
        assert torch.all(parameter.grad.abs() > 0)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert mean.model.weight.grad is None
    assert not mean.model.weight.requires_grad

    restored = LearnableAffineMean(Parabola(keepdim), input_dim=2).double()
    restored.load_state_dict(mean.state_dict())
    torch.testing.assert_close(restored(x), mean(x))


def test_affine_mean_validation_and_unfrozen_model():
    with pytest.raises(ValueError, match="positive integer"):
        LearnableAffineMean(Parabola(), input_dim=0)
    mean = LearnableAffineMean(Parabola(), input_dim=2, fixed_model=False)
    with pytest.raises(ValueError, match="input_dim"):
        mean(torch.ones(3, 1))
    with pytest.raises(ValueError, match="wrapped model"):
        LearnableAffineMean(torch.nn.Identity(), input_dim=2)(torch.ones(3, 2))
    mean(torch.ones(3, 2)).sum().backward()
    assert mean.model.weight.grad is not None


def test_affine_mean_priors_in_gp_likelihood():
    prior = LearnableAffineMean(
        Parabola(),
        input_dim=2,
        input_scale_prior=NormalPrior(torch.ones(2), torch.tensor([0.2, 0.3])),
        input_offset_prior=NormalPrior(torch.zeros(2), torch.tensor([0.8, 1.2])),
        output_scale_prior=NormalPrior(1.0, 0.4),
        output_offset_prior=NormalPrior(0.0, 2.0),
    ).double()
    constructor = StandardModelConstructor(
        mean_modules={"y": prior}, trainable_mean_keys=["y"], train_model=False
    )
    data = pd.DataFrame(
        {"x1": [-1.0, 0.0, 1.0], "x2": [0.3, 0.6, -0.4], "y": [1.5, 0.8, 2.0]}
    )
    gp = constructor.build_model(
        ["x1", "x2"], ["y"], data, input_bounds={"x1": [-2, 2], "x2": [-1, 1]}
    ).models[0]
    affine = gp.mean_module.model
    affine.initialize(
        input_scale=1.1, input_offset=0.2, output_scale=0.9, output_offset=0.3
    )
    registered = [
        item for item in gp.named_priors() if item[0].startswith("mean_module._model.")
    ]
    assert len(registered) == 4
    for name, module, registered_prior, closure, setter in registered:
        parameter_name = name.rsplit(".", 1)[-1].removesuffix("_prior")
        torch.testing.assert_close(
            registered_prior.scale, getattr(prior, f"{parameter_name}_prior").scale
        )
        assert setter is not None
        setter(module, closure(module).detach().clone())

    gp.train()
    output = gp(*gp.train_inputs)
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    likelihood = gp.likelihood(output).log_prob(gp.train_targets)
    prior_terms = sum(
        p.log_prob(closure(module)).sum()
        for _, module, p, closure, _ in gp.named_priors()
    )
    torch.testing.assert_close(
        mll(output, gp.train_targets),
        (likelihood + prior_terms) / gp.train_targets.numel(),
    )
    (-mll(output, gp.train_targets)).backward()
    for parameter in affine.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("trainable", [False, True])
def test_affine_mean_joint_gp_fit(trainable):
    x = torch.linspace(-2, 2, 15, dtype=torch.double)
    y = 1.4 * (x - 0.6).square() + 0.7
    prior = LearnableAffineMean(
        Parabola(),
        input_dim=1,
        input_scale_prior=NormalPrior(1.0, 0.2),
        input_offset_prior=NormalPrior(0.0, 2.0),
        output_scale_prior=NormalPrior(1.0, 0.5),
        output_offset_prior=NormalPrior(0.0, 2.0),
    ).double()
    constructor = StandardModelConstructor(
        mean_modules={"y": prior},
        trainable_mean_keys=["y"] if trainable else [],
        use_low_noise_prior=True,
    )
    gp = constructor.build_model(
        ["x"],
        ["y"],
        pd.DataFrame({"x": x.numpy(), "y": y.numpy()}),
        input_bounds={"x": [-2, 2]},
    ).models[0]
    fitted = gp.mean_module.model
    if trainable:
        initial_error = (prior(x[:, None]) - y).square().mean()
        fitted_error = (fitted(x[:, None]) - y).square().mean()
        assert fitted_error < 0.05 * initial_error
        for name in ("input_scale", "input_offset", "output_scale", "output_offset"):
            assert not torch.allclose(getattr(fitted, name), getattr(prior, name))
    else:
        torch.testing.assert_close(fitted(x[:, None]), prior(x[:, None]))
        assert not any(p.requires_grad for p in fitted.parameters())

    gp.eval()
    query = x[:3].reshape(3, 1, 1).requires_grad_()
    posterior = gp.posterior(query)
    assert posterior.mean.shape == (3, 1, 1)
    posterior.mean.sum().backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()
