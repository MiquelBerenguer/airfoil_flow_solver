# 2D Potential Flow Solver: Cylinders and NACA Airfoils

A Python solver that computes how air flows around a body, how the pressure changes on its surface, and how much lift it produces. The finite-difference solver is written from scratch, compiled with Numba, and checked against analytical solutions.

![Streamlines and velocity around a cylinder](figures/aim_a_streamlines.png)

## Results at a glance

| Check | Solver | Theory |
|---|---|---|
| NACA 0012 lift slope (Δx = c/80) | 1.089 × 2π per rad | 1.092 × 2π (with thickness correction) |
| Peak speed at r = 1.2R, cylinder (Δx = D/40) | 1.700 U∞ | 1.694 U∞ (unbounded flow) |
| Speed-up caused by the channel walls (H = 6D) | +2.13% | +2.14% (Allen–Vincenti) |
| Drag coefficient, NACA 0012, 0° to 8° (control volume) | below 0.001 in magnitude | 0 (d'Alembert's paradox) |
| Best SOR relaxation factor, of those tested | 1.90 | 1.95 |

## Does it match theory?

**Pressure around a cylinder.** The computed pressure follows the exact solution, and gets closer as the grid is refined.

![Pressure coefficient compared with the analytical solution](figures/aim_a_validation_Cp.png)

**Lift of an airfoil.** Lift is computed in two independent ways: from the circulation (Kutta–Joukowski) and from a momentum balance on a box around the airfoil. They agree to within 0.3%.

![NACA 0012 lift and drag against angle of attack](figures/aim_f_naca_lift_curve.png)

## How lift appears

In an ideal flow, the equations alone don't fix the lift: many solutions are possible. The physical one is where the flow leaves the sharp trailing edge smoothly, known as the Kutta condition. The solver finds it by bisection on the value of the stream function on the body.

Left: no circulation, so the flow wraps around the trailing edge. Right: Kutta condition applied, so it leaves smoothly.

![Flow at the trailing edge without and with the Kutta condition](figures/aim_e_naca_kutta_TE.png)

The same effect on a cylinder: adding circulation moves the stagnation points (yellow) and speeds up the flow on one side.

![Cylinder with negative, zero and positive circulation](figures/aim_e_cylinder_streamlines.png)

## Making it fast

The solver uses successive over-relaxation (SOR). Changing the relaxation factor from 1.0 to 1.9 cuts the work from 1871 iterations to 215, about 8.7 times fewer, and the main loop is compiled to machine code with Numba.

![Iterations to converge against relaxation factor](figures/aim_b_omega.png)

## How it works

1. The flow is described by a stream function ψ that satisfies Laplace's equation, ∇²ψ = 0.
2. The equation is discretised with second-order central differences on a uniform grid.
3. SOR iterates until the largest change in a sweep falls below a set tolerance.
4. Velocity comes from the derivatives of ψ, and pressure from Bernoulli's equation.
5. Circulation and forces are integrated from the velocity and pressure fields.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python aima.py
```

Figures are saved in `figures/`. `aime.py` takes about 7 minutes because it solves the Kutta condition for five angles of attack. Use `aime.py --reuse` to redraw its plots from the saved results.

| File | What it does |
|---|---|
| `solver.py` | Grid, geometry, SOR solver, velocity, pressure, circulation, forces, Kutta condition |
| `aima.py` | Reference cylinder case and validation |
| `aimb.py` | Grid, tolerance, relaxation factor and channel size studies |
| `aimc.py` | Effect of flow speed and fluid density |
| `aimd.py` | Cylinder compared with NACA 0006, 0012 and 0018 |
| `aime.py` | Circulation, stagnation points and Kutta condition |
| `aimf.py` | Lift, drag and the lift curve |

## Limitations

- The flow is ideal: no viscosity, so no friction drag, boundary layer or stall.
- Curved surfaces are approximated by a staircase of grid cells. Lift integrated directly from the cylinder's surface pressure is still 9% off on the finest grid (Δx = D/80), which is why the control-volume method is used as the main check.
- The airfoil lift is not fully grid-independent. At 4°, it is 1.110, 1.098 and 1.139 times the thin-airfoil value for Δx = c/40, c/80 and c/160.
