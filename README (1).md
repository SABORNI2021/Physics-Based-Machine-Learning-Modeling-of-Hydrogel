# Physics-constrained ML for Neo-Hookean BG-COL hydrogels

A neural network predicts the effective shear modulus `mu_eff` of a bioglass–collagen
composite hydrogel from its microstructure (filler fraction `phi`, particle radius `r`).
Stress comes from a Neo-Hookean strain-energy function by automatic differentiation:

    W(λ) = mu_eff / 2 · (λ² + 2/λ − 3)        (incompressible, uniaxial)
    P(λ) = dW/dλ = mu_eff · (λ − λ⁻²)

This makes the model stress-free at λ = 1 and thermodynamically consistent. A plain
black-box MLP `(phi, r, λ) → P` is trained on the same data for comparison.

Both models train only on λ = 1.0–1.2 (the 20 % strain range of Shokrollahi et al.,
Appl. Sci. 2022, 12, 10835). They are then tested on λ = 0.7–2.0, which covers
compression and large stretch.

## Files

| File | What it is |
|---|---|
| `hydrogel_neohookean_piml.py` | The full script: data generation, both models, training, evaluation, figures |
| `requirements.txt` | Python packages needed |
| `metrics.json` | Test-set metrics written by the script |
| `fig1_stress_stretch.png` | Stress–stretch curves for three held-out microstructures |
| `fig2_mu_parity.png` | Predicted vs true `mu_eff` for the 400 test microstructures |
| `fig3_error_vs_stretch.png` | Mean absolute stress error vs stretch for both models |

## How to run

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python hydrogel_neohookean_piml.py
```

It runs on CPU in a few minutes and writes `metrics.json` and the three figures to the
current folder. Seeds are fixed (`torch.manual_seed(0)`, `np.random.seed(0)`), so reruns
give the same numbers on the same machine and library versions.

## Data and assumptions

No experimental stress–stretch data are used. The ground truth is synthetic:

- Collagen matrix: E = 3 kPa, ν ≈ 0.5, so mu_m = E/3 = 1 kPa (the paper's AFM value)
- Rigid BG particles: phi = 0.17–0.59, r = 0.5–1.5 µm (ranges from the paper's Table 1)
- `mu_eff = mu_m · (1 + 2.5 phi + 14.1 phi²) · (1 + 0.10 (1/r − 1))`
  (Guth–Gold amplification times a mild particle-size factor)
- 3 % multiplicative noise on the training stresses; test stresses are noise-free
- 2000 microstructures, split 80/20 (1600 train, 400 test), as in the paper

The ground truth is itself Neo-Hookean, so the physics-constrained model has the
correct functional form by construction. Its extrapolation advantage over the black-box
model is therefore a best case. With real data, the material may stiffen beyond
Neo-Hookean at large stretch, and a richer energy (Mooney–Rivlin, Ogden, Gent) may be
needed.

## Extending to real data

- Replace `mu_true()` / `build()` with stress–stretch curves from Abaqus RVE
  simulations (NEOHOOKE matrix) or tensile/compression tests.
- Replace the `(phi, r)` input with microstructure images passed through a CNN
  encoder that outputs `mu_eff` (or several energy parameters).
- To change the constitutive model, edit `PhysicsNH.energy()`; the stress still comes
  from autograd.
