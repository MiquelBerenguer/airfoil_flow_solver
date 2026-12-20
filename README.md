# Flow around bodies of different shapes (MF project, variant 1C)

2D steady, incompressible, inviscid flow around a cylinder and a NACA 00XX airfoil in a channel.
Stream function ψ from Laplace's equation, second-order finite differences, SOR solver.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python aima.py      # one script per aim: aima.py ... aimf.py
```

`aime.py` takes about 7 minutes (Kutta bisection for 5 angles of attack). It saves the result in
`results/kutta_naca0012.json`, which `aimf.py` reuses. Run `aime.py --reuse` to replot without
recomputing. `aimf.py` also accepts `kutta_naca0012.json` next to it, so it runs without running
`aime.py` first. Figures go to `figures/`.

## Files

| File | Content |
|---|---|
| `solver.py` | Grid, body mask, boundary conditions, SOR (compiled with Numba), velocity, pressure, circulation, forces, Kutta condition |
| `aima.py` | (a) Reference case: ψ, V, p; validation against the exact cylinder solution |
| `aimb.py` | (b) Numerical parameters: Δx, ε, ω, H, L |
| `aimc.py` | (c) Physical parameters: U∞, ρ |
| `aimd.py` | (d) Geometry: cylinder vs NACA 0006/0012/0018 |
| `aime.py` | (e) Body boundary condition ψb: circulation, stagnation points, Kutta condition |
| `aimf.py` | (f) Forces: d'Alembert, Kutta–Joukowski, lift curve CL(α) |
