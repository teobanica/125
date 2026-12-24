# Sound speeds in a Sutherland gas of ytterbium atoms

**Opus 5.6 and Banica 2.2** (December 2026)

## Summary

An atom of ytterbium 173 has 6 spin states, and the repulsion between 2 atoms does not
depend on their states. On a line this gas is described by the equations of Sutherland.
When the populations p_1 > ... > p_K of the states are different, there is one sound for
each of them. The main results are as follows:

- An exact law. Each sound has its own Fermi momentum S_j, which is a function of the
  populations, and the derivatives of this function give the speed and the composition
  of the sound. For an ordinary mixture of 2 condensates such functions do not exist.
- All these functions satisfy the same differential equation, whose coefficients come from
  the energy. So the energy, as a function of the populations, determines step by step the
  speeds and the compositions of all the sounds.
- The most populated state always gives the fastest sound. The other sounds can exchange
  their order, already for 3 states, and this has a computer proof.
- For equal populations, a short proof of the law which relates the speeds of the density
  sound and of the spin sounds.
- For equal populations and at the same pressure, a fermion always needs more room than a
  boson, its sound is faster, and the product of the density and of the speed of sound is
  smaller. There are also bounds for the energy, at every coupling.
- For K states the additional room is close to pi^2 hbar^2 / 3mg K^2, and the 2 products
  differ by terms of order K^(-4), which are computed.
- The speeds for the experiment with ytterbium 173 in Florence, and the sounds which one
  should see when the populations are different.

## Contents

- `125.pdf`, `125.tex`: the paper.
- Python programs, listed below, with their results in the folder `data`.

## Programs

| File | Content | Section |
|------|---------|---------|
| `nested.py` | module: the gas with different populations, with the edges, the dressed charges, the speeds and the energy | 1, 2 |
| `law.py` | the test of the law, for 2, 3 and 4 populations, and the mixture of 2 condensates | 3 |
| `finite.py` | independent test, with a finite number of atoms | 3 |
| `rebuild.py` | the speeds from the energy alone, for 2 and 3 states | 4 |
| `order.py` | the order of the speeds, for random edges | 5 |
| `certificate.py` | the computer proof that 2 of the sounds can exchange their order | 5 |
| `limits.py` | equal and almost equal populations, and weak repulsion | 6, 7 |
| `bosons.py` | module and tables: equal populations, against bosons | 8, 10 |
| `pressure.py` | 2 gases with different numbers of states, at the same pressure | 9, 10 |
| `ytterbium.py` | the composition and the shares of the sounds, and the speeds in the units of the experiment | 7, 11 |
| `trap.py` | the cloud in the tubes of Florence | 11 |
| `figures.py` | the coordinates of the points in the pictures | |

## Running the code

The programs run with Python 3, from the folder which contains them, and they print their
results:

```sh
python3 law.py
python3 rebuild.py
python3 certificate.py
python3 pressure.py
python3 trap.py
```

They need numpy and scipy, and `certificate.py` needs also mpmath. The longest ones take a
few minutes. In the programs the units are hbar = 2m = 1 and c = mg/hbar^2 = 1, except in
`ytterbium.py` and `trap.py`, where the results are in micrometers and mm/s. The bosons are
denoted by K = 0. In `certificate.py` the inequalities are verified with integers. The
other programs are numerical, without rigorous error bounds, and the proofs of the theorems
do not depend on them.
