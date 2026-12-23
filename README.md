# Inertial zeros of the Newtonian three-body problem

Run the scripts from this directory with Python 3 and assertions enabled. The reference runs used Python 3.12 and python-flint 0.9.0. The output is collected in `checks.txt`. The three TeX files contain plot coordinates, also embedded in the manuscript.

## Proofs and checks

```sh
python3 -m pip install sympy python-flint==0.9.0
python3 collinear.py
python3 masses.py
python3 scattering_zero.py
python3 simplify.py
python3 certify.py
python3 fold.py
```

| Sections | Script | Computation |
|---|---|---|
| 1, 2 | `collinear.py` | Contact of order four for masses 18, 1, 9 and rational bisection for the collinear example |
| 2-4 | `masses.py` | Exact algebraic identities and rational bounds for the largest mass, the crossing and the exceptional ratio. Reproduces the four solutions for masses 1 and 2 shown in the introduction. Writes `massplots.tex` for the two mass curves, the mass triangle and the two projections of circular motions |
| 5 | `scattering_zero.py` | Exact field identities at infinity for noncollinear velocities |
| 6 | `simplify.py` | Exact reduction to the gap ratio and a coefficient sign test for both third-order obstructions |
| 6 | `lineproof.py` | Independent, slower exact verification using resultants and Sturm sequences |
| 7 | `certify.py` | Local existence, uniqueness for the tested equations and the first nonzero field coefficients for all three examples |
| 7 | `fold.py` | Continuation of the zero through the origin in the third example, the fold, its square root expansion and a separate branch |

The checks in `masses.py` use rational arithmetic and symbolic differentiation. Only the illustrations and decimal displays use floating point. The normalization, plot scales and colors are specified in the standalone manuscript.

The local certificates and the continuation use Arb balls at 256-bit precision. The decimal seeds in `certify.py` lead to dyadic centers. Each test encloses exact initial data in a box of radius 2^(-92) in twelve variables. For the singular first example the code replaces one equation. The proof for the three near misses in Section 7 explains why the original system also has an isolated solution. The data printed in the paper are rounded for display.

The continuation in `fold.py` switches from time to the negative horizontal coordinate as the independent variable. This makes it possible to follow the same curve as it turns back in time. Ordinary floating point numbers help with choices of panels and starting guesses. All bounds proving existence, agreement between panels and the fold are checked with balls.

## Figures and numerical experiments

```sh
python3 -m pip install numpy scipy mpmath
python3 concavity.py
python3 lineescape.py
python3 nearmisses.py
python3 pictures.py
python3 figure.py
```

| Sections | Script | Computation |
|---|---|---|
| 6 | `concavity.py` | Numerical check of the identity for the second derivative of b |
| 6 | `lineescape.py` | Direct numerical expansion of the collinear balances |
| 7 | `nearmisses.py` | Search within the symmetric family with 40 decimal digits of working precision |
| 2, 7 | `pictures.py` | The collinear family and the trajectories of the three bodies in the third example |
| 7 | `figure.py` | Repeats the continuation and writes `trajectory.tex` for the physical zero and `coordinates.tex` for the two plots against time |

The Newton iterates printed at the end of pictures.py illustrate the branch switch. They are excluded from the plots. The three body trajectories are plotted over [-3,3]. The 45 points of the zero in the plane cover only the interval between its birth and death. Each planar sample is checked to six decimals. Coordinates for the two time plots are rescaled for TikZ and serve only for display.

## Random searches in Section 7

```sh
python3 -m pip install jax
python3 search.py rest 1 10
python3 search.py plane 1 10
python3 search.py space 1 10
```

The last arguments specify the seed and the number of rounds, with 4,000 starts per round. In `rest` the center of mass is at rest in the frame of the proposed zero. The individual velocities may be nonzero. The other modes omit the momentum constraint and test the field one order further.

| Mode | Accepted in original run | Accepted on rerun | Off center in both |
|---|---:|---:|---:|
| rest | 37,275 | 37,269 | 2,096 |
| plane | 18,491 | 18,486 | 173 |
| space | 20,125 | 20,127 | 35 |

A hit has squared residual below 10^(-20). Off center means that the distance of the center of mass from the origin exceeds 0.001 in the search normalization. Solver counts can vary slightly with the numerical environment. They include repeated hits and cannot establish that the three classes exhaust all solutions. The reference log gives the original search output.
