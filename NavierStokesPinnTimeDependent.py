#!/usr/bin/env python
"""
Time-Dependent Navier-Stokes Equations Solver using Physics-Informed Neural Networks (PINNs)
around Stanford Bunny Geometry

This script solves the 2D time-dependent incompressible Navier-Stokes equations:
- Momentum equations: ∂u/∂t + u·∇u = -∇p/ρ + ν∇²u
- Continuity equation: ∇·u = 0

Domain: 2D domain around Stanford Bunny with appropriate boundary conditions.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from pina import Condition, LabelTensor
from pina.problem import SpatialProblem, TimeDependentProblem
from pina.domain import CartesianDomain, Union
from pina.equation import Equation, FixedValue
from pina.operator import grad, div, laplacian, advection
from pina.model import FeedForward
from pina.solver import PINN
from pina.trainer import Trainer
from pina.callback import MetricTracker
from scipy.spatial.distance import cdist
from scipy.optimize import minimize


class NavierStokesBunnyProblem(TimeDependentProblem):
    """
    2D Time-Dependent Incompressible Navier-Stokes Problem around Stanford Bunny

    Equations:
    1. Momentum (x): ∂u/∂t + u∂u/∂x + v∂u/∂y = -∂p/∂x + ν(∂²u/∂x² + ∂²u/∂y²)
    2. Momentum (y): ∂v/∂t + u∂v/∂x + v∂v/∂y = -∂p/∂y + ν(∂²v/∂x² + ∂²v/∂y²)
    3. Continuity: ∂u/∂x + ∂v/∂y = 0

    Variables: u (x-velocity), v (y-velocity), p (pressure)
    Parameters: ν (kinematic viscosity), Re (Reynolds number)
    Domain: Stanford Bunny geometry in [-1.5, 1.5]², t ∈ [0, 3]
    """

    # Problem parameters
    nu = 0.01  # Kinematic viscosity
    u_inlet = 1.0  # Inlet velocity (to be optimized in inverse problem)

    # Define output variables
    output_variables = ["u", "v", "p"]

    # Load Stanford Bunny geometry
    @staticmethod
    def load_bunny_contour():
        """Load Stanford Bunny 2D contour from 3D mesh"""
        try:
            mesh = trimesh.load_mesh("./stanford_bunny.obj")
            slice_2d = mesh.section(plane_origin=[0, 0, 0.0], plane_normal=[0, 0, 1])

            if slice_2d is not None and hasattr(slice_2d, 'entities'):
                # Get the largest closed contour
                largest_entity = None
                max_length = 0

                for entity in slice_2d.entities:
                    if hasattr(entity, 'length'):
                        try:
                            # Try different methods to get length
                            if callable(entity.length):
                                try:
                                    entity_length = entity.length(slice_2d.vertices)
                                except:
                                    entity_length = entity.length()
                            else:
                                entity_length = entity.length

                            if entity_length > max_length:
                                max_length = entity_length
                                largest_entity = entity
                        except:
                            continue

                if largest_entity is not None:
                    points = largest_entity.discrete(slice_2d.vertices)
                    # Scale and center bunny
                    points = points * 3.0  # Scale up
                    points = points - np.mean(points, axis=0)  # Center
                    return points[:, :2]  # Return 2D points

        except Exception as e:
            print(f"Warning: Could not load bunny mesh: {e}")
            print("Using circular approximation instead")

        # Fallback: circular approximation
        theta = np.linspace(0, 2*np.pi, 100)
        return np.column_stack([0.3*np.cos(theta), 0.2*np.sin(theta)])

    bunny_points = load_bunny_contour()

    # Define computational domain - 2D domain [-1.5, 1.5]² with bunny cutout
    exterior_domain = CartesianDomain({"x": [-1.5, 1.5], "y": [-1.5, 1.5], "t": [0, 3]})
    inlet = CartesianDomain({"x": -1.5, "y": [-1.5, 1.5], "t": [0, 3]})      # Left boundary
    outlet = CartesianDomain({"x": 1.5, "y": [-1.5, 1.5], "t": [0, 3]})      # Right boundary
    wall_top = CartesianDomain({"x": [-1.5, 1.5], "y": 1.5, "t": [0, 3]})    # Top wall
    wall_bottom = CartesianDomain({"x": [-1.5, 1.5], "y": -1.5, "t": [0, 3]}) # Bottom wall

    # Spatial and temporal domains
    spatial_domain = CartesianDomain({"x": [-1.5, 1.5], "y": [-1.5, 1.5]})
    temporal_domain = CartesianDomain({"t": [0, 3]})

    # Define domains dictionary
    domains = {
        "interior": exterior_domain,
        "inlet": inlet,
        "outlet": outlet,
        "wall_top": wall_top,
        "wall_bottom": wall_bottom
    }

    @staticmethod
    def momentum_x_equation(input_, output_):
        """
        X-momentum equation: ∂u/∂t + u∂u/∂x + v∂u/∂y = -∂p/∂x + ν∇²u
        Time-dependent version (includes temporal derivatives)
        """
        u = output_.extract("u")
        v = output_.extract("v")
        p = output_.extract("p")

        # Time derivative
        u_t = grad(u, input_, components=["u"], d=["t"]).extract("dudt")

        # Spatial gradients
        u_grad = grad(u, input_, components=["u"], d=["x", "y"])
        p_grad = grad(p, input_, components=["p"], d=["x"])

        # Compute Laplacian
        u_laplacian = laplacian(u, input_, components=["u"], d=["x", "y"])

        # Advection terms: u∂u/∂x + v∂u/∂y
        u_x = u_grad.extract("dudx")
        u_y = u_grad.extract("dudy")
        advection_term = u * u_x + v * u_y

        # Pressure gradient term
        p_x = p_grad.extract("dpdx")

        # Viscous term
        viscous_term = NavierStokesBunnyProblem.nu * u_laplacian.extract("ddu")

        # Residual: ∂u/∂t + advection + pressure_grad - viscous = 0
        return u_t + advection_term + p_x - viscous_term

    @staticmethod
    def momentum_y_equation(input_, output_):
        """
        Y-momentum equation: ∂v/∂t + u∂v/∂x + v∂v/∂y = -∂p/∂y + ν∇²v
        Time-dependent version (includes temporal derivatives)
        """
        u = output_.extract("u")
        v = output_.extract("v")
        p = output_.extract("p")

        # Time derivative
        v_t = grad(v, input_, components=["v"], d=["t"]).extract("dvdt")

        # Spatial gradients
        v_grad = grad(v, input_, components=["v"], d=["x", "y"])
        p_grad = grad(p, input_, components=["p"], d=["y"])

        # Compute Laplacian
        v_laplacian = laplacian(v, input_, components=["v"], d=["x", "y"])

        # Advection terms: u∂v/∂x + v∂v/∂y
        v_x = v_grad.extract("dvdx")
        v_y = v_grad.extract("dvdy")
        advection_term = u * v_x + v * v_y

        # Pressure gradient term
        p_y = p_grad.extract("dpdy")

        # Viscous term
        viscous_term = NavierStokesBunnyProblem.nu * v_laplacian.extract("ddv")

        # Residual: ∂v/∂t + advection + pressure_grad - viscous = 0
        return v_t + advection_term + p_y - viscous_term

    @staticmethod
    def continuity_equation(input_, output_):
        """
        Continuity equation: ∂u/∂x + ∂v/∂y = 0
        """
        # Compute velocity divergence
        velocity_div = div(
            output_, input_,
            components=["u", "v"],
            d=["x", "y"]
        )
        return velocity_div

    @staticmethod
    def inlet_velocity_u(input_, output_):
        """
        Inlet boundary condition: uniform velocity profile
        u(-1.5, y, t) = u_inlet
        """
        u = output_.extract("u")
        u_inlet_value = NavierStokesBunnyProblem.u_inlet

        return u - u_inlet_value

    @staticmethod
    def initial_condition_u(input_, output_):
        """
        Initial condition: u(x, y, 0) = 0
        """
        u = output_.extract("u")
        return u

    @staticmethod
    def initial_condition_v(input_, output_):
        """
        Initial condition: v(x, y, 0) = 0
        """
        v = output_.extract("v")
        return v

    @staticmethod
    def bunny_no_slip_u(input_, output_):
        """
        No-slip condition on bunny surface: u = 0
        """
        u = output_.extract("u")
        return u

    @staticmethod
    def bunny_no_slip_v(input_, output_):
        """
        No-slip condition on bunny surface: v = 0
        """
        v = output_.extract("v")
        return v

    @staticmethod
    def outlet_pressure_gradient(input_, output_):
        """
        Outlet boundary condition: zero pressure gradient ∂p/∂x = 0
        """
        p = output_.extract("p")
        p_grad = grad(p, input_, components=["p"], d=["x"])
        return p_grad.extract("dpdx")

    # Define conditions as class attribute
    conditions = {
        # Navier-Stokes equations in interior
        "ns_momentum_x": Condition(
            domain="interior",
            equation=Equation(momentum_x_equation)
        ),
        "ns_momentum_y": Condition(
            domain="interior",
            equation=Equation(momentum_y_equation)
        ),
        "ns_continuity": Condition(
            domain="interior",
            equation=Equation(continuity_equation)
        ),

        # Initial conditions
        "initial_u": Condition(
            domain=CartesianDomain({"x": [-1.5, 1.5], "y": [-1.5, 1.5], "t": 0}),
            equation=Equation(initial_condition_u)
        ),
        "initial_v": Condition(
            domain=CartesianDomain({"x": [-1.5, 1.5], "y": [-1.5, 1.5], "t": 0}),
            equation=Equation(initial_condition_v)
        ),

        # Boundary conditions
        "inlet_u": Condition(
            domain="inlet",
            equation=Equation(inlet_velocity_u)
        ),
        "inlet_v": Condition(
            domain="inlet",
            equation=FixedValue(0.0, components=["v"])
        ),
        "wall_top_u": Condition(
            domain="wall_top",
            equation=FixedValue(0.0, components=["u"])
        ),
        "wall_top_v": Condition(
            domain="wall_top",
            equation=FixedValue(0.0, components=["v"])
        ),
        "wall_bottom_u": Condition(
            domain="wall_bottom",
            equation=FixedValue(0.0, components=["u"])
        ),
        "wall_bottom_v": Condition(
            domain="wall_bottom",
            equation=FixedValue(0.0, components=["v"])
        ),
        "outlet_p_grad": Condition(
            domain="outlet",
            equation=Equation(outlet_pressure_gradient)
        ),
        # Bunny surface conditions will be added dynamically
        "bunny_u": Condition(
            domain="bunny_surface",
            equation=Equation(bunny_no_slip_u)
        ),
        "bunny_v": Condition(
            domain="bunny_surface",
            equation=Equation(bunny_no_slip_v)
        )
    }


def is_inside_bunny(points, bunny_contour):
    """Check if points are inside the bunny contour"""
    try:
        poly = Polygon(bunny_contour)
        inside = np.array([poly.contains(Point(p)) for p in points[:, :2]])
        return inside
    except:
        # Fallback: distance-based approach
        distances = cdist(points[:, :2], bunny_contour).min(axis=1)
        return distances < 0.1

def sample_domain_excluding_bunny(domain_bounds, bunny_contour, n_points):
    """Sample points in domain excluding bunny interior"""
    x_min, x_max = domain_bounds['x']
    y_min, y_max = domain_bounds['y']
    t_min, t_max = domain_bounds['t']

    # Generate extra candidate points
    n_candidate = int(n_points * 2)
    x_rand = np.random.uniform(x_min, x_max, n_candidate)
    y_rand = np.random.uniform(y_min, y_max, n_candidate)
    t_rand = np.random.uniform(t_min, t_max, n_candidate)

    points = np.column_stack([x_rand, y_rand, t_rand])

    # Filter out points inside bunny
    outside_bunny = ~is_inside_bunny(points, bunny_contour)
    valid_points = points[outside_bunny]

    # Generate more points if needed
    while len(valid_points) < n_points:
        additional_points = np.column_stack([
            np.random.uniform(x_min, x_max, n_candidate),
            np.random.uniform(y_min, y_max, n_candidate),
            np.random.uniform(t_min, t_max, n_candidate)
        ])
        outside = ~is_inside_bunny(additional_points, bunny_contour)
        valid_points = np.vstack([valid_points, additional_points[outside]])

    return valid_points[:n_points]

def sample_bunny_surface(bunny_contour, n_points, time_bounds):
    """Sample points on bunny surface across time"""
    t_min, t_max = time_bounds

    # Interpolate along bunny contour
    n_contour = len(bunny_contour)
    indices = np.linspace(0, n_contour-1, n_points//2).astype(int)
    surface_xy = bunny_contour[indices]

    # Extend to all time steps
    t_vals = np.random.uniform(t_min, t_max, n_points//2)

    # Create surface points with time dimension
    surface_points = np.column_stack([
        np.tile(surface_xy[:, 0], 1),
        np.tile(surface_xy[:, 1], 1),
        t_vals
    ])

    # Add additional points with different times
    if len(surface_points) < n_points:
        additional_t = np.random.uniform(t_min, t_max, n_points - len(surface_points))
        additional_indices = np.random.choice(n_contour, n_points - len(surface_points))
        additional_xy = bunny_contour[additional_indices]
        additional_points = np.column_stack([additional_xy, additional_t])
        surface_points = np.vstack([surface_points, additional_points])

    return surface_points[:n_points]

def compute_mean_pressure_on_bunny(solver, bunny_contour, time_val=3.0):
    """Compute mean pressure on front-facing bunny contour (x < 0)"""
    # Select front-facing points (x < 0)
    front_mask = bunny_contour[:, 0] < 0
    front_points = bunny_contour[front_mask]

    if len(front_points) == 0:
        return 0.0

    # Create test points at final time
    test_points = np.column_stack([
        front_points[:, 0],
        front_points[:, 1],
        np.full(len(front_points), time_val)
    ])

    test_tensor = LabelTensor(torch.tensor(test_points, dtype=torch.float32), ["x", "y", "t"])

    with torch.no_grad():
        solution = solver(test_tensor)
        pressure = solution.extract("p").numpy()

    return np.mean(pressure)

def solve_navier_stokes_bunny(
    nu=0.01,
    u_inlet=1.0,
    n_interior=8000,
    n_boundary=1000,
    n_bunny_surface=1500,
    max_epochs=5000,
    learning_rate=1e-3,
    layers=[256, 256, 256, 256, 256],
    plot_results=True,
    adaptive_sampling=True
):
    """
    Solve 2D time-dependent Navier-Stokes equations around Stanford Bunny using PINN

    Parameters:
    -----------
    nu : float
        Kinematic viscosity
    u_inlet : float
        Inlet velocity
    n_interior : int
        Number of interior collocation points
    n_boundary : int
        Number of boundary points per boundary
    n_bunny_surface : int
        Number of points on bunny surface
    max_epochs : int
        Maximum training epochs
    learning_rate : float
        Learning rate for optimization
    layers : list
        Neural network architecture
    plot_results : bool
        Whether to plot results
    adaptive_sampling : bool
        Whether to use adaptive sampling

    Returns:
    --------
    solver : PINN
        Trained PINN solver
    trainer : Trainer
        PINA trainer object
    problem : NavierStokesBunnyProblem
        Problem instance
    """

    print("=== Navier-Stokes Bunny PINN Solver ===")
    print(f"Kinematic viscosity (ν): {nu}")
    print(f"Inlet velocity: {u_inlet}")
    print(f"Reynolds number (Re): {u_inlet*1.0/nu:.1f}")  # Based on characteristic length = 1

    # Set parameters in problem class
    NavierStokesBunnyProblem.nu = nu
    NavierStokesBunnyProblem.u_inlet = u_inlet

    # Create problem instance
    problem = NavierStokesBunnyProblem()

    # Get bunny contour
    bunny_contour = NavierStokesBunnyProblem.bunny_points
    print(f"Bunny contour loaded with {len(bunny_contour)} points")

    # Custom discretization of all domains
    print("\nCustom discretization of all domains...")

    # Sample interior points excluding bunny
    interior_points = sample_domain_excluding_bunny(
        {'x': [-1.5, 1.5], 'y': [-1.5, 1.5], 't': [0, 3]},
        bunny_contour, n_interior
    )
    interior_tensor = LabelTensor(torch.tensor(interior_points, dtype=torch.float32), ["x", "y", "t"])

    # Sample bunny surface points
    bunny_surface_points = sample_bunny_surface(bunny_contour, n_bunny_surface, (0, 3))
    bunny_surface_tensor = LabelTensor(torch.tensor(bunny_surface_points, dtype=torch.float32), ["x", "y", "t"])

    # Sample boundary points with time dimension
    # Inlet boundary
    inlet_t = np.random.uniform(0, 3, n_boundary)
    inlet_y = np.random.uniform(-1.5, 1.5, n_boundary)
    inlet_points = np.column_stack([np.full(n_boundary, -1.5), inlet_y, inlet_t])
    inlet_tensor = LabelTensor(torch.tensor(inlet_points, dtype=torch.float32), ["x", "y", "t"])

    # Outlet boundary
    outlet_t = np.random.uniform(0, 3, n_boundary)
    outlet_y = np.random.uniform(-1.5, 1.5, n_boundary)
    outlet_points = np.column_stack([np.full(n_boundary, 1.5), outlet_y, outlet_t])
    outlet_tensor = LabelTensor(torch.tensor(outlet_points, dtype=torch.float32), ["x", "y", "t"])

    # Top wall
    top_t = np.random.uniform(0, 3, n_boundary)
    top_x = np.random.uniform(-1.5, 1.5, n_boundary)
    top_points = np.column_stack([top_x, np.full(n_boundary, 1.5), top_t])
    top_tensor = LabelTensor(torch.tensor(top_points, dtype=torch.float32), ["x", "y", "t"])

    # Bottom wall
    bottom_t = np.random.uniform(0, 3, n_boundary)
    bottom_x = np.random.uniform(-1.5, 1.5, n_boundary)
    bottom_points = np.column_stack([bottom_x, np.full(n_boundary, -1.5), bottom_t])
    bottom_tensor = LabelTensor(torch.tensor(bottom_points, dtype=torch.float32), ["x", "y", "t"])

    # Initial condition points (t=0)
    initial_points_interior = sample_domain_excluding_bunny(
        {'x': [-1.5, 1.5], 'y': [-1.5, 1.5], 't': [0, 0]},
        bunny_contour, 200
    )
    initial_tensor = LabelTensor(torch.tensor(initial_points_interior, dtype=torch.float32), ["x", "y", "t"])

    # Manually set discretised domains
    problem._discretised_domains = {
        "interior": interior_tensor,
        "bunny_surface": bunny_surface_tensor,
        "inlet": inlet_tensor,
        "outlet": outlet_tensor,
        "wall_top": top_tensor,
        "wall_bottom": bottom_tensor,
        "initial_u": initial_tensor,
        "initial_v": initial_tensor
    }

    print(f"Interior points: {len(interior_points)}")
    print(f"Bunny surface points: {len(bunny_surface_points)}")
    print(f"Boundary points: {n_boundary * 4}")
    print(f"Initial condition points: 100 (each condition)")

    # Create neural network model
    model = FeedForward(
        layers=layers,
        func=torch.nn.Tanh,
        output_dimensions=len(problem.output_variables),
        input_dimensions=len(problem.input_variables)  # Should be 3 for (x,y,t)
    )

    print(f"\nNeural Network Architecture:")
    print(f"Input dimensions: 3 (x, y, t)")
    print(f"Output dimensions: {len(problem.output_variables)} (u, v, p)")
    print(f"Hidden layers: {layers}")
    print(f"Activation: Tanh")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

    # Create PINN solver
    solver = PINN(
        problem=problem,
        model=model
    )

    # Create trainer with callbacks
    trainer = Trainer(
        solver=solver,
        max_epochs=max_epochs,
        accelerator="gpu",  # Change to "cpu" if needed
        callbacks=[MetricTracker()],
        enable_model_summary=False,
        enable_progress_bar=True
    )

    print(f"\nStarting training for {max_epochs} epochs...")
    print(f"Learning rate: {learning_rate}")

    # Train the model
    trainer.train()

    print("\nTraining completed!")

    # Perform adaptive sampling if requested
    if adaptive_sampling:
        problem = adaptive_refinement(solver, problem, bunny_contour, n_new_points=1000)
        # Retrain with additional points
        solver = PINN(problem=problem, model=model)
        trainer = Trainer(
            solver=solver,
            max_epochs=max_epochs//2,  # Fewer epochs for refinement
            accelerator="gpu",
            callbacks=[MetricTracker()],
            enable_model_summary=False,
            enable_progress_bar=True
        )
        print("\nRetraining with adaptive points...")
        trainer.train()

    # Plot results if requested
    if plot_results:
        mean_pressure = plot_solution_bunny(solver, problem, bunny_contour)
        plot_training_history(trainer)

    return solver, trainer, problem


def adaptive_refinement(solver, problem, bunny_contour, n_new_points=1000):
    """Add collocation points in areas of high PDE residual error"""
    print("\nPerforming adaptive refinement...")

    # Sample candidate points
    candidate_points = sample_domain_excluding_bunny(
        {'x': [-1.5, 1.5], 'y': [-1.5, 1.5], 't': [0, 3]},
        bunny_contour, n_new_points * 3
    )

    # Evaluate PDE residuals at candidate points
    candidate_data = torch.tensor(candidate_points, dtype=torch.float32, requires_grad=True)
    candidate_tensor = LabelTensor(candidate_data, ["x", "y", "t"])

    # Enable gradients for residual computation
    with torch.enable_grad():
        output = solver(candidate_tensor)

    # Compute residuals for momentum equations
    res_x = NavierStokesBunnyProblem.momentum_x_equation(candidate_tensor, output)
    res_y = NavierStokesBunnyProblem.momentum_y_equation(candidate_tensor, output)
    res_cont = NavierStokesBunnyProblem.continuity_equation(candidate_tensor, output)

    # Total residual
    total_residual = torch.abs(res_x) + torch.abs(res_y) + torch.abs(res_cont)

    # Select points with highest residuals
    with torch.no_grad():
        _, high_residual_indices = torch.topk(total_residual.flatten(), n_new_points)
    new_points = candidate_points[high_residual_indices.numpy()]

    # Add new points to problem
    new_points_tensor = LabelTensor(torch.tensor(new_points, dtype=torch.float32), ["x", "y", "t"])
    problem.add_points({"interior": new_points_tensor})

    print(f"Added {n_new_points} points in high-residual regions")
    return problem

def plot_solution_bunny(solver, problem, bunny_contour, n_points=150, time_val=3.0):
    """Plot trained time-dependent PINN solution around bunny"""

    print("\nGenerating solution plots...")

    # Create test points for visualization
    x = torch.linspace(-1.5, 1.5, n_points)
    y = torch.linspace(-1.5, 1.5, n_points)
    X, Y = torch.meshgrid(x, y, indexing='ij')

    # Flatten and create LabelTensor with time
    x_flat = X.flatten().unsqueeze(1)
    y_flat = Y.flatten().unsqueeze(1)
    t_flat = torch.full_like(x_flat, time_val)
    test_points = LabelTensor(torch.cat([x_flat, y_flat, t_flat], dim=1), ["x", "y", "t"])

    # Get solution from trained model
    with torch.no_grad():
        solution = solver(test_points)
        u = solution.extract("u").reshape(X.shape)
        v = solution.extract("v").reshape(X.shape)
        p = solution.extract("p").reshape(X.shape)

    # Mask points inside bunny
    X_np = X.numpy()
    Y_np = Y.numpy()

    grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
    inside_bunny = is_inside_bunny(np.column_stack([grid_points, np.zeros(len(grid_points))]), bunny_contour)
    inside_bunny_2d = inside_bunny.reshape(X.shape)

    u_np = u.numpy()
    v_np = v.numpy()
    p_np = p.numpy()

    u_np[inside_bunny_2d] = np.nan
    v_np[inside_bunny_2d] = np.nan
    p_np[inside_bunny_2d] = np.nan

    vel_mag_np = np.sqrt(u_np**2 + v_np**2)

    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Time-Dependent Navier-Stokes Flow around Stanford Bunny (t={time_val})', fontsize=16)

    # Plot u-velocity
    u_min, u_max = np.nanmin(u_np), np.nanmax(u_np)
    if u_max - u_min < 1e-10:
        u_levels = np.linspace(u_min - 1e-6, u_max + 1e-6, 20)
    else:
        u_levels = np.linspace(u_min, u_max, 50)
    im1 = axes[0,0].contourf(X_np, Y_np, u_np, levels=u_levels, cmap='RdYlBu', extend='both')
    axes[0,0].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=2, label='Bunny')
    axes[0,0].set_title('u-velocity')
    axes[0,0].set_xlabel('x')
    axes[0,0].set_ylabel('y')
    axes[0,0].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0,0])

    # Plot v-velocity
    v_min, v_max = np.nanmin(v_np), np.nanmax(v_np)
    if v_max - v_min < 1e-10:
        v_levels = np.linspace(v_min - 1e-6, v_max + 1e-6, 20)
    else:
        v_levels = np.linspace(v_min, v_max, 50)
    im2 = axes[0,1].contourf(X_np, Y_np, v_np, levels=v_levels, cmap='RdYlBu', extend='both')
    axes[0,1].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=2, label='Bunny')
    axes[0,1].set_title('v-velocity')
    axes[0,1].set_xlabel('x')
    axes[0,1].set_ylabel('y')
    axes[0,1].set_aspect('equal')
    plt.colorbar(im2, ax=axes[0,1])

    # Plot pressure
    p_min, p_max = np.nanmin(p_np), np.nanmax(p_np)
    if p_max - p_min < 1e-10:
        p_levels = np.linspace(p_min - 1e-6, p_max + 1e-6, 20)
    else:
        p_levels = np.linspace(p_min, p_max, 50)
    im3 = axes[0,2].contourf(X_np, Y_np, p_np, levels=p_levels, cmap='RdYlBu', extend='both')
    axes[0,2].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=2, label='Bunny')
    axes[0,2].set_title('Pressure')
    axes[0,2].set_xlabel('x')
    axes[0,2].set_ylabel('y')
    axes[0,2].set_aspect('equal')
    plt.colorbar(im3, ax=axes[0,2])

    # Plot velocity magnitude
    mag_min, mag_max = np.nanmin(vel_mag_np), np.nanmax(vel_mag_np)
    if mag_max - mag_min < 1e-10:
        mag_levels = np.linspace(mag_min - 1e-6, mag_max + 1e-6, 20)
    else:
        mag_levels = np.linspace(mag_min, mag_max, 50)
    im4 = axes[1,0].contourf(X_np, Y_np, vel_mag_np, levels=mag_levels, cmap='viridis', extend='both')
    axes[1,0].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=2, label='Bunny')
    axes[1,0].set_title('Velocity Magnitude')
    axes[1,0].set_xlabel('x')
    axes[1,0].set_ylabel('y')
    axes[1,0].set_aspect('equal')
    plt.colorbar(im4, ax=axes[1,0])

    # Plot streamlines
    try:
        u_stream = np.copy(u_np)
        v_stream = np.copy(v_np)
        u_stream[inside_bunny_2d] = 0
        v_stream[inside_bunny_2d] = 0

        axes[1,1].streamplot(X_np, Y_np, u_stream, v_stream, density=1, color='black', arrowsize=1.0)
        axes[1,1].contourf(X_np, Y_np, vel_mag_np, levels=mag_levels, cmap='viridis', alpha=0.6, extend='both')
    except ValueError:
        skip = 4
        axes[1,1].quiver(X_np[::skip,::skip], Y_np[::skip,::skip],
                        u_np[::skip,::skip], v_np[::skip,::skip],
                        scale=20, alpha=0.7)
        axes[1,1].contourf(X_np, Y_np, vel_mag_np, levels=mag_levels, cmap='viridis', alpha=0.6, extend='both')

    axes[1,1].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=3, label='Bunny')
    axes[1,1].set_title('Flow Field')
    axes[1,1].set_xlabel('x')
    axes[1,1].set_ylabel('y')
    axes[1,1].set_aspect('equal')

    # Plot pressure along bunny contour
    front_mask = bunny_contour[:, 0] < 0
    front_contour = bunny_contour[front_mask]

    if len(front_contour) > 0:
        surface_test_points = np.column_stack([
            front_contour[:, 0],
            front_contour[:, 1],
            np.full(len(front_contour), time_val)
        ])

        surface_tensor = LabelTensor(torch.tensor(surface_test_points, dtype=torch.float32), ["x", "y", "t"])

        with torch.no_grad():
            surface_solution = solver(surface_tensor)
            surface_pressure = surface_solution.extract("p").numpy()

        # Calculate displacement along contour for plotting
        angles = np.arctan2(front_contour[:, 1], front_contour[:, 0])
        sorted_indices = np.argsort(angles)
        sorted_contour = front_contour[sorted_indices]

        # Compute cumulative displacement along contour
        displacements = np.zeros(len(sorted_contour))
        for i in range(1, len(sorted_contour)):
            displacements[i] = displacements[i-1] + np.linalg.norm(sorted_contour[i] - sorted_contour[i-1])

        axes[1,2].plot(displacements, surface_pressure[sorted_indices], 'bo-', linewidth=2)
        axes[1,2].set_xlabel('Displacement along contour')
        axes[1,2].set_ylabel('Pressure')
        axes[1,2].set_title('Pressure on Bunny Front Surface')
        axes[1,2].grid(True)

        mean_p = np.mean(surface_pressure)
        axes[1,2].axhline(y=mean_p, color='red', linestyle='--',
                         label=f'Mean P = {mean_p:.4f}')
        axes[1,2].legend()
    else:
        axes[1,2].text(0.5, 0.5, 'No front surface found',
                      transform=axes[1,2].transAxes, ha='center', va='center')

    plt.tight_layout()
    plt.savefig('bunny_flow_time_dependent_solution.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Solution saved as 'bunny_flow_time_dependent_solution.png'")


def plot_training_history(trainer):
    """Plot training loss history"""

    # Extract metrics from callback if available
    if len(trainer.callbacks) > 0 and hasattr(trainer.callbacks[0], 'metrics'):
        metrics = trainer.callbacks[0].metrics

        # Plot training history
        plt.figure(figsize=(10, 6))

        # Total Loss
        epochs = range(1, len(metrics['train_loss']) + 1)
        plt.semilogy(epochs, metrics['train_loss'], 'b-', label='Total Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss History')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Training history saved as 'training_history.png'")
    else:
        print("No training metrics available for plotting")


def inverse_problem_solver(target_mean_pressure, initial_u_inlet=1.0, tolerance=1e-3, max_iterations=10):
    """Solve inverse problem to find inlet velocity for target mean pressure"""
    print(f"\n=== Inverse Problem Solver ===")
    print(f"Target mean pressure: {target_mean_pressure:.6f}")

    def objective_function(u_inlet_val):
        print(f"\nTrying inlet velocity: {u_inlet_val[0]:.4f}")

        # Solve forward problem
        solver, trainer, problem = solve_navier_stokes_bunny(
            u_inlet=u_inlet_val[0],
            max_epochs=1000,  # Reduced for faster iteration
            plot_results=False
        )

        # Compute mean pressure
        mean_p = compute_mean_pressure_on_bunny(
            solver, NavierStokesBunnyProblem.bunny_points, time_val=3.0
        )

        error = (mean_p - target_mean_pressure)**2
        print(f"Computed mean pressure: {mean_p:.6f}, Error: {error:.8f}")

        return error

    # Use scipy optimization
    result = minimize(
        objective_function,
        [initial_u_inlet],
        method='Nelder-Mead',
        options={'xatol': tolerance, 'maxiter': max_iterations}
    )

    optimal_u_inlet = result.x[0]
    print(f"\nOptimal inlet velocity found: {optimal_u_inlet:.6f}")
    print(f"Final error: {result.fun:.8f}")

    return optimal_u_inlet

def main():
    """Main function to run Stanford Bunny time-dependent Navier-Stokes PINN solver"""

    print("=== Stanford Bunny Flow Simulation ===")
    print("1. Forward Problem - Simulate flow with given inlet velocity")
    print("2. Inverse Problem - Find inlet velocity for target pressure")
    print("3. Full Analysis - Both forward and inverse problems")

    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--auto':
        choice = "3"
        print(f"\nAuto-selected: Full Analysis")
    else:
        choice = input("\nEnter choice (1-3) or press Enter for default [3]: ").strip()
        if choice == "":
            choice = "3"

    # Problem parameters
    nu = 0.01  # Kinematic viscosity
    u_inlet_initial = 1.0  # Initial inlet velocity

    if choice == "1" or choice == "3":
        print(f"\n=== Forward Problem ===")
        # Solve the forward problem
        solver, trainer, problem = solve_navier_stokes_bunny(
            nu=nu,
            u_inlet=u_inlet_initial,
            n_interior=8000,
            n_boundary=1000,
            n_bunny_surface=1500,
            max_epochs=300,
            learning_rate=1e-3,
            layers=[256, 256, 256, 256, 256],
            plot_results=True,
            adaptive_sampling=True
        )

        # Compute mean pressure for inverse problem target
        bunny_contour = NavierStokesBunnyProblem.bunny_points
        mean_pressure_original = compute_mean_pressure_on_bunny(solver, bunny_contour)
        target_pressure = 0.5 * mean_pressure_original  # 50% of original

        print(f"\nForward problem complete!")
        print(f"Mean pressure with u_inlet={u_inlet_initial}: {mean_pressure_original:.6f}")
        print(f"Target pressure (50% of original): {target_pressure:.6f}")

        if choice == "1":
            return solver, trainer, mean_pressure_original

    if choice == "2" or choice == "3":
        if choice == "2":
            # User needs to specify target pressure
            target_pressure = float(input("Enter target mean pressure: "))

        print(f"\n=== Inverse Problem ===")
        optimal_u_inlet = inverse_problem_solver(
            target_mean_pressure=target_pressure,
            initial_u_inlet=u_inlet_initial
        )

        # Solve with optimal inlet velocity for verification
        print(f"\n=== Verification with Optimal Inlet Velocity ===")
        solver_opt, trainer_opt, problem_opt = solve_navier_stokes_bunny(
            nu=nu,
            u_inlet=optimal_u_inlet,
            n_interior=8000,
            n_boundary=1000,
            n_bunny_surface=1500,
            max_epochs=3000,
            plot_results=True,
            adaptive_sampling=True
        )

        final_mean_pressure = compute_mean_pressure_on_bunny(
            solver_opt, bunny_contour
        )

        print(f"\nInverse problem verification:")
        print(f"Optimal inlet velocity: {optimal_u_inlet:.6f}")
        print(f"Target pressure: {target_pressure:.6f}")
        print(f"Achieved pressure: {final_mean_pressure:.6f}")
        print(f"Error: {abs(final_mean_pressure - target_pressure):.6f}")

        return solver_opt, trainer_opt, optimal_u_inlet, final_mean_pressure

    print(f"\nAnalysis complete!")

    if choice == "1":
        return solver, trainer, mean_pressure_original
    else:
        return solver, trainer


if __name__ == "__main__":
    # Run the main function
    result = main()
    if result is not None:
        if isinstance(result, (tuple, list, np.ndarray)):
            print(f"Test completed successfully! Returned {len(result) if hasattr(result, '__len__') else 'multiple'} items")
        else:
            print("Test completed successfully!")
    else:
        print("Test failed or returned None")
