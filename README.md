# leap-c-lab

Example environments, OCP definitions, planners, and controller/planner abstractions for `leap-c`.

This package depends on the core `leap-c` differentiable acados/PyTorch layer.

To let a network set the parameters of a planner, `leapc_lab.policy.PlannerPolicy` joins a network
(`leapc_lab.networks`), a bounded distribution over named parameters (`leapc_lab.distributions`,
`create_distribution`) and any planner. Its gradient passes through the solver.
