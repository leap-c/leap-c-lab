"""In this module, we manage all the example environments, controllers and planners."""

from importlib import import_module
from pathlib import Path
from typing import Any, Literal, TypeAlias
from warnings import warn

from gymnasium import Env

from leapc_lab.controller import CtxType, ParameterizedController
from leapc_lab.distributions import BoundedDistribution, BoxSpace
from leapc_lab.planner import ControllerFromPlanner, ParameterizedPlanner

ExampleEnvName = Literal[
    "cartpole", "cartpole_balance", "chain", "i4b", "mass_spring_damper", "pointmass"
]
ENV_REGISTRY: dict[str, tuple[str, str]] = {
    "cartpole": ("leapc_lab.cartpole.env", "CartPoleEnv"),
    "cartpole_balance": ("leapc_lab.cartpole.env", "CartPoleBalanceEnv"),
    "chain": ("leapc_lab.chain.env", "ChainEnv"),
    # The upstream i4b RoomHeatEnv: flat-array obs (not the i4b planner's dict
    # contract), data-driven scenarios from i4b.data. Construction requires the
    # i4b-specific kwargs, e.g.:
    #   create_env("i4b", hp_model="Heatpump_AW", method="4R3C", mdot_HP=0.25,
    #              building="sfh_1919_1948_0_soc", days=1,
    #              internal_gain_profile="i4b/data/profiles/InternalGains/"
    #                                    "ResidentialDetached.csv")
    # Weather resolves from the wheel for the standard Freiburg buildings
    # (one-time PVGIS download otherwise), gains profiles are package-relative
    # since both ship inside the i4b wheel (leap-c/i4b#1).
    "i4b": ("i4b.gym_interface.room_env", "RoomHeatEnv"),
    "mass_spring_damper": ("leapc_lab.mass_spring_damper.env", "MassSpringDamperEnv"),
    "pointmass": ("leapc_lab.pointmass.env", "PointMassEnv"),
}


def create_env(env_name: ExampleEnvName, **kw: Any) -> Env:
    """Create an environment based on the given name.

    Args:
        env_name: Name of the environment.
        **kw: Additional keyword arguments passed to the environment constructor.

    Returns:
        An instance of the requested environment.
    """
    if env_name not in ENV_REGISTRY:
        raise ValueError(f"Environment '{env_name}' is not registered.")

    module_path, cls_name = ENV_REGISTRY[env_name]
    module = import_module(module_path)
    cls = getattr(module, cls_name, None)
    if cls is None:
        raise ValueError(f"Class '{cls_name}' not found in module '{module_path}'.")
    return cls(**kw)


PLANNER_REGISTRY: dict[str, tuple[str, str, str, dict[str, Any]]] = {
    "cartpole": (
        "leapc_lab.cartpole.planner",
        "CartPolePlanner",
        "CartPolePlannerConfig",
        {},
    ),
    "chain": ("leapc_lab.chain.planner", "ChainPlanner", "ChainPlannerConfig", {}),
    "mass_spring_damper": (
        "leapc_lab.mass_spring_damper.planner",
        "MassSpringDamperPlanner",
        "MassSpringDamperPlannerConfig",
        {},
    ),
    "pointmass": (
        "leapc_lab.pointmass.planner",
        "PointMassPlanner",
        "PointMassPlannerConfig",
        {},
    ),
    "i4b": ("leapc_lab.i4b.planner", "I4bPlanner", "I4bPlannerConfig", {}),
}
ExamplePlannerName = Literal[
    "cartpole",
    "chain",
    "mass_spring_damper",
    "pointmass",
    "i4b",
]


CONTROLLER_REGISTRY = {}
# controllers are a superset of planners
ExampleControllerName: TypeAlias = ExamplePlannerName


def _create_from_registry(
    kind: Literal["planner", "controller"],
    name: str,
    reuse_code_base_dir: Path | None,
    **kwargs: Any,
) -> ParameterizedPlanner[CtxType] | ParameterizedController[CtxType]:
    """Helper to create a planner or controller from the corresponding registry."""
    registry = PLANNER_REGISTRY if kind == "planner" else CONTROLLER_REGISTRY
    if name not in registry:
        raise ValueError(f"{kind.capitalize()} '{name}' is not registered or does not exist.")

    module_path, cls_name, cfg_cls_name, default_cfg_kwargs = registry[name]
    module = import_module(module_path)
    cls = getattr(module, cls_name, None)
    cfg_cls = getattr(module, cfg_cls_name, None)
    if cls is None or cfg_cls is None:
        raise ValueError(
            f"{kind.capitalize()} class '{cls_name}' or config class '{cfg_cls_name}' not found "
            f"in module '{module_path}'."
        )

    cfg = cfg_cls(**default_cfg_kwargs, **kwargs)
    kwargs_cls = {"cfg": cfg}
    if reuse_code_base_dir is not None:
        export_directory = reuse_code_base_dir / name
        try:
            return cls(**kwargs_cls, export_directory=export_directory)
        except TypeError as e:
            if "export_directory" not in str(e):
                raise  # unrelated TypeError, re-raise it
            warn(
                f"{cls.__name__} does not support 'export_directory' argument; ignoring "
                f"'reuse_code_base_dir' for this {kind}.",
                RuntimeWarning,
                2,
            )
    return cls(**kwargs_cls)


def create_planner(
    planner_name: ExamplePlannerName, reuse_code_base_dir: Path | None = None, **kwargs: Any
) -> ParameterizedPlanner[CtxType]:
    """Create a planner.

    Args:
        planner_name: Name of the planner.
        reuse_code_base_dir: Directory to reuse code base from, e.g., generated code.
        **kwargs: Additional keyword arguments passed to the planner's config constructor.

    Returns:
        An instance of the requested planner.
    """
    return _create_from_registry("planner", planner_name, reuse_code_base_dir, **kwargs)


def create_controller(
    controller_name: ExampleControllerName, reuse_code_base_dir: Path | None = None, **kwargs: Any
) -> ParameterizedController[CtxType]:
    """Create a controller or create a planner and wrap it as a controller.

    Args:
        controller_name: Name of the controller.
        reuse_code_base_dir: Directory to reuse code base from, e.g., generated code.
        **kwargs: Additional keyword arguments passed to the controller's config constructor.

    Returns:
        An instance of the requested controller.
    """
    if controller_name in PLANNER_REGISTRY:
        planner = create_planner(controller_name, reuse_code_base_dir, **kwargs)
        return ControllerFromPlanner(planner)
    return _create_from_registry("controller", controller_name, reuse_code_base_dir, **kwargs)


DISTRIBUTION_REGISTRY: dict[str, tuple[str, str]] = {
    "squashed_gaussian": ("leapc_lab.distributions", "SquashedGaussian"),
    "beta": ("leapc_lab.distributions", "Beta"),
}
DistributionName = Literal["squashed_gaussian", "beta"]


def create_distribution(
    distribution_name: DistributionName, space: BoxSpace, **kwargs: Any
) -> BoundedDistribution:
    """Create a bounded distribution over the parameters of a planner.

    Args:
        distribution_name: Name of the distribution.
        space: The named, bounded parameters that the distribution covers.
        **kwargs: Additional keyword arguments passed to the distribution's constructor.

    Returns:
        An instance of the requested distribution, for a `leapc_lab.policy.PlannerPolicy`.
    """
    if distribution_name not in DISTRIBUTION_REGISTRY:
        raise ValueError(f"Distribution '{distribution_name}' is not registered.")
    module_path, cls_name = DISTRIBUTION_REGISTRY[distribution_name]
    return getattr(import_module(module_path), cls_name)(space, **kwargs)
