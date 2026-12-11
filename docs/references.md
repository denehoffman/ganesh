# Algorithm references

Cite the exact ganesh version you used from [CITATION.cff](../CITATION.cff),
along with the references for your method. Each section has a copyable
BibTeX block.

## Certified global minimization

- **Interval subdivision and lower-bound search.** Skelboe gives an early
  interval subdivision algorithm, and Moore develops the approach for
  enclosing the range over a multivariate box. ganesh subdivides the box
  with the lowest retained lower bound and discards boxes whose lower
  bound exceeds the current certified upper bound.
  [Skelboe (1974)](https://doi.org/10.1007/BF01933121) ·
  [Moore (1976)](https://doi.org/10.1007/BF02241975)
- **Centered mean-value bounds.** With midpoint `c` and box `X`, ganesh
  intersects the natural enclosure with `f(c) + G(X) · (X − c)`, where
  `G(X)` encloses the gradient throughout `X`. It also uses this form over
  each child with the parent's midpoint, value, and gradient enclosure to
  derive a child lower bound before evaluating the objective on that child.
  [Caprani and Madsen (1980)](https://doi.org/10.1007/BF02259640) ·
  [Rall (1983)](https://doi.org/10.1137/0514019)
- **Second-order interval Taylor bounds.** When derivative enclosures are
  available on a sufficiently narrow box, ganesh uses the gradient at
  the midpoint and the interval Hessian over the whole box. The enclosure
  `f(c) + G(c) · d + ½ dᵀ H(X) d` with `d = X − c` can raise the
  lower bound. Hansen discusses the full-box Hessian form in §3 and
  uses a sharper coordinatewise variant for the objective cutoff in §7.
  Rall derives the interval forms and discusses outward rounding.
  [Hansen (1980)](https://doi.org/10.1007/BF01396702) ·
  [Rall (1983)](https://doi.org/10.1137/0514019)
- **Gradient-based split direction.** With a usable gradient enclosure,
  the split score is the coordinate width times the largest absolute
  endpoint of its partial derivative interval. This is Rule C in the
  cited paper. ganesh compares these scores in log space.
  [Csendes and Ratz (1997)](https://doi.org/10.1137/S0036142995281528)

The derivative formulas use outward-rounded [maryada interval arithmetic](https://github.com/denehoffman/maryada).
The optional seed, extra budget on resume, and checkpointed frontier are
part of the ganesh solver interface.

<details>

<summary>BibTeX</summary>

```bibtex
@article{skelboe1974interval,
  author = {Skelboe, Stig},
  title = {Computation of Rational Interval Functions},
  journal = {BIT Numerical Mathematics},
  year = {1974},
  volume = {14},
  number = {1},
  pages = {87--95},
  doi = {10.1007/BF01933121}
}

@article{moore1976range,
  author = {Moore, R. E.},
  title = {On Computing the Range of a Rational Function of {n} Variables over a Bounded Region},
  journal = {Computing},
  year = {1976},
  volume = {16},
  number = {1--2},
  pages = {1--15},
  doi = {10.1007/BF02241975}
}

@article{caprani1980meanvalue,
  author = {Caprani, Ole and Madsen, Kaj},
  title = {Mean Value Forms in Interval Analysis},
  journal = {Computing},
  year = {1980},
  volume = {25},
  number = {2},
  pages = {147--154},
  doi = {10.1007/BF02259640}
}

@article{hansen1980interval,
  author = {Hansen, Eldon},
  title = {Global Optimization Using Interval Analysis---The Multi-Dimensional Case},
  journal = {Numerische Mathematik},
  year = {1980},
  volume = {34},
  number = {3},
  pages = {247--270},
  doi = {10.1007/BF01396702}
}

@article{rall1983intervalforms,
  author = {Rall, L. B.},
  title = {Mean Value and {Taylor} Forms in Interval Analysis},
  journal = {SIAM Journal on Mathematical Analysis},
  year = {1983},
  volume = {14},
  number = {2},
  pages = {223--238},
  doi = {10.1137/0514019}
}

@article{csendes1997subdivision,
  author = {Csendes, T. and Ratz, D.},
  title = {Subdivision Direction Selection in Interval Methods for Global Optimization},
  journal = {SIAM Journal on Numerical Analysis},
  year = {1997},
  volume = {34},
  number = {3},
  pages = {922--938},
  doi = {10.1137/S0036142995281528}
}
```

</details>


## Gradient and least-squares methods

- **L-BFGS-B.** Limited-memory quasi-Newton updates with a generalized Cauchy
  point and a bound-constrained subspace step.
  [Byrd et al. (1995)](https://doi.org/10.1137/0916069)
- **Adam.** Adaptive first and second gradient moments with bias correction.
  [Kingma and Ba (2015)](https://arxiv.org/abs/1412.6980)
- **Nonlinear conjugate gradient.** The references give the supported
  coefficient families. ganesh clips the Polak–Ribière and Hestenes–Stiefel
  coefficients at zero.
  [Hestenes and Stiefel (1952)](https://doi.org/10.6028/jres.049.044) ·
  [Fletcher and Reeves (1964)](https://doi.org/10.1093/comjnl/7.2.149) ·
  [Polak and Ribière (1969)](https://numdam.org/item/M2AN_1969__3_1_35_0/) ·
  [Dai and Yuan (1999)](https://doi.org/10.1137/S1052623497318992) ·
  [Hager and Zhang (2005)](https://doi.org/10.1137/030601880)
- **Projected gradient.** Takes a projected gradient trial and backtracks
  along the feasible segment. The intersection projector uses Dykstra's
  algorithm.
  [Levitin and Polyak (1966)](https://doi.org/10.1016/0041-5553(66)90114-5) ·
  [Bertsekas (1976)](https://doi.org/10.1109/TAC.1976.1101194) ·
  [Boyle and Dykstra (1986)](https://doi.org/10.1007/978-1-4613-9940-7_3)
- **Trust region.** Supports a Cauchy point or a Powell dogleg step on the
  local quadratic model.
  [Powell (1970)](https://doi.org/10.1016/B978-0-12-597050-1.50006-3) ·
  [Nocedal and Wright (2006), chapter 4](https://doi.org/10.1007/978-0-387-40065-5)
- **Levenberg–Marquardt.** Damped nonlinear least squares. Moré discusses
  implementation and parameter scaling. Huber gives the optional robust loss.
  [Levenberg (1944)](https://doi.org/10.1090/qam/10666) ·
  [Marquardt (1963)](https://doi.org/10.1137/0111030) ·
  [Moré (1978)](https://doi.org/10.1007/BFb0067700) ·
  [Huber (1964)](https://doi.org/10.1214/aoms/1177703732)
- **Variable projection.** Eliminates the linear coefficients from a separable
  nonlinear least-squares problem before minimizing over the nonlinear
  parameters.
  [Golub and Pereyra (1973)](https://doi.org/10.1137/0710036) ·
  [O’Leary and Rust (2013)](https://doi.org/10.1007/s10589-012-9492-9)

<details>

<summary>BibTeX</summary>

```bibtex
@article{byrd1995limited,
  author = {Byrd, Richard H. and Lu, Peihuang and Nocedal, Jorge and Zhu, Ciyou},
  title = {A Limited Memory Algorithm for Bound Constrained Optimization},
  journal = {SIAM Journal on Scientific Computing},
  year = {1995},
  volume = {16},
  number = {5},
  pages = {1190--1208},
  doi = {10.1137/0916069}
}

@inproceedings{kingma2015adam,
  author = {Kingma, Diederik P. and Ba, Jimmy},
  title = {{Adam}: A Method for Stochastic Optimization},
  booktitle = {International Conference on Learning Representations},
  year = {2015},
  url = {https://arxiv.org/abs/1412.6980}
}

@article{hestenes1952methods,
  author = {Hestenes, Magnus R. and Stiefel, Eduard},
  title = {Methods of Conjugate Gradients for Solving Linear Systems},
  journal = {Journal of Research of the National Bureau of Standards},
  year = {1952},
  volume = {49},
  number = {6},
  pages = {409--436},
  doi = {10.6028/jres.049.044}
}

@article{fletcher1964function,
  author = {Fletcher, R. and Reeves, C. M.},
  title = {Function Minimization by Conjugate Gradients},
  journal = {The Computer Journal},
  year = {1964},
  volume = {7},
  number = {2},
  pages = {149--154},
  doi = {10.1093/comjnl/7.2.149}
}

@article{polak1969note,
  author = {Polak, E. and Ribi{\`e}re, G.},
  title = {Note sur la convergence de m{\'e}thodes de directions conjugu{\'e}es},
  journal = {Revue fran{\c{c}}aise d'informatique et de recherche op{\'e}rationnelle. S{\'e}rie rouge},
  year = {1969},
  volume = {3},
  number = {R1},
  pages = {35--43},
  doi = {10.1051/m2an/196903R100351},
  url = {https://numdam.org/item/M2AN_1969__3_1_35_0/}
}

@article{dai1999nonlinear,
  author = {Dai, Y. H. and Yuan, Y.},
  title = {A Nonlinear Conjugate Gradient Method with a Strong Global Convergence Property},
  journal = {SIAM Journal on Optimization},
  year = {1999},
  volume = {10},
  number = {1},
  pages = {177--182},
  doi = {10.1137/S1052623497318992}
}

@article{hager2005new,
  author = {Hager, William W. and Zhang, Hongchao},
  title = {A New Conjugate Gradient Method with Guaranteed Descent and an Efficient Line Search},
  journal = {SIAM Journal on Optimization},
  year = {2005},
  volume = {16},
  number = {1},
  pages = {170--192},
  doi = {10.1137/030601880}
}

@article{levitin1966constrained,
  author = {Levitin, E. S. and Polyak, B. T.},
  title = {Constrained Minimization Methods},
  journal = {USSR Computational Mathematics and Mathematical Physics},
  year = {1966},
  volume = {6},
  number = {5},
  pages = {1--50},
  doi = {10.1016/0041-5553(66)90114-5}
}

@article{bertsekas1976gradient,
  author = {Bertsekas, Dimitri P.},
  title = {On the {Goldstein--Levitin--Polyak} Gradient Projection Method},
  journal = {IEEE Transactions on Automatic Control},
  year = {1976},
  volume = {21},
  number = {2},
  pages = {174--184},
  doi = {10.1109/TAC.1976.1101194}
}

@incollection{boyle1986method,
  author = {Boyle, James P. and Dykstra, Richard L.},
  title = {A Method for Finding Projections onto the Intersection of Convex Sets in Hilbert Spaces},
  booktitle = {Advances in Order Restricted Statistical Inference},
  editor = {Dykstra, Richard L. and Robertson, Tim and Wright, Farrol T.},
  series = {Lecture Notes in Statistics},
  volume = {37},
  publisher = {Springer},
  year = {1986},
  pages = {28--47},
  doi = {10.1007/978-1-4613-9940-7_3}
}

@incollection{powell1970new,
  author = {Powell, M. J. D.},
  title = {A New Algorithm for Unconstrained Optimization},
  booktitle = {Nonlinear Programming},
  editor = {Rosen, J. B. and Mangasarian, O. L. and Ritter, K.},
  publisher = {Academic Press},
  year = {1970},
  pages = {31--65},
  doi = {10.1016/B978-0-12-597050-1.50006-3}
}

@book{nocedal2006numerical,
  author = {Nocedal, Jorge and Wright, Stephen J.},
  title = {Numerical Optimization},
  edition = {2},
  publisher = {Springer},
  year = {2006},
  doi = {10.1007/978-0-387-40065-5}
}

@article{levenberg1944method,
  author = {Levenberg, Kenneth},
  title = {A Method for the Solution of Certain Non-Linear Problems in Least Squares},
  journal = {Quarterly of Applied Mathematics},
  year = {1944},
  volume = {2},
  number = {2},
  pages = {164--168},
  doi = {10.1090/qam/10666}
}

@article{marquardt1963algorithm,
  author = {Marquardt, Donald W.},
  title = {An Algorithm for Least-Squares Estimation of Nonlinear Parameters},
  journal = {Journal of the Society for Industrial and Applied Mathematics},
  year = {1963},
  volume = {11},
  number = {2},
  pages = {431--441},
  doi = {10.1137/0111030}
}

@incollection{more1978levenberg,
  author = {Mor{\'e}, Jorge J.},
  title = {The {Levenberg--Marquardt} Algorithm: Implementation and Theory},
  booktitle = {Numerical Analysis},
  editor = {Watson, G. A.},
  series = {Lecture Notes in Mathematics},
  volume = {630},
  publisher = {Springer},
  year = {1978},
  pages = {105--116},
  doi = {10.1007/BFb0067700}
}

@article{huber1964robust,
  author = {Huber, Peter J.},
  title = {Robust Estimation of a Location Parameter},
  journal = {The Annals of Mathematical Statistics},
  year = {1964},
  volume = {35},
  number = {1},
  pages = {73--101},
  doi = {10.1214/aoms/1177703732}
}

@article{golub1973variableprojection,
  author = {Golub, Gene H. and Pereyra, Victor},
  title = {The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate},
  journal = {SIAM Journal on Numerical Analysis},
  year = {1973},
  volume = {10},
  number = {2},
  pages = {413--432},
  doi = {10.1137/0710036}
}

@article{oleary2013variableprojection,
  author = {O'Leary, Dianne P. and Rust, Bert W.},
  title = {Variable Projection for Nonlinear Least Squares Problems},
  journal = {Computational Optimization and Applications},
  year = {2013},
  volume = {54},
  number = {3},
  pages = {579--593},
  doi = {10.1007/s10589-012-9492-9}
}
```

</details>

## Line searches

- **Armijo backtracking.** Uses the sufficient-decrease condition.
  [Armijo (1966)](https://doi.org/10.2140/pjm.1966.16.1)
- **Moré–Thuente.** The ganesh variant searches for strong-Wolfe steps and
  can accept an Armijo-decreasing step at a finite bound with a negative
  directional derivative.
  [Moré and Thuente (1994)](https://doi.org/10.1145/192115.192132)
- **Hager–Zhang.** Uses an approximate-Wolfe line search.
  [Hager and Zhang (2005)](https://doi.org/10.1137/030601880).
  The BibTeX entry appears under [Gradient and least-squares methods](#gradient-and-least-squares-methods).

<details>

<summary>BibTeX</summary>

```bibtex
@article{armijo1966minimization,
  author = {Armijo, Larry},
  title = {Minimization of Functions Having {Lipschitz} Continuous First Partial Derivatives},
  journal = {Pacific Journal of Mathematics},
  year = {1966},
  volume = {16},
  number = {1},
  pages = {1--3},
  doi = {10.2140/pjm.1966.16.1}
}

@article{more1994line,
  author = {Mor{\'e}, Jorge J. and Thuente, David J.},
  title = {Line Search Algorithms with Guaranteed Sufficient Decrease},
  journal = {ACM Transactions on Mathematical Software},
  year = {1994},
  volume = {20},
  number = {3},
  pages = {286--307},
  doi = {10.1145/192115.192132}
}
```

</details>

## Gradient-free and population methods

- **Nelder–Mead.** The simplex method with optional dimension-dependent
  coefficients.
  [Nelder and Mead (1965)](https://doi.org/10.1093/comjnl/7.4.308) ·
  [Gao and Han (2012)](https://doi.org/10.1007/s10589-010-9329-3)
- **Simulated annealing.** Uses temperature-dependent acceptance of uphill
  trials.
  [Kirkpatrick et al. (1983)](https://doi.org/10.1126/science.220.4598.671)
- **CMA-ES.** Combines rank-one and rank-μ covariance updates. The active
  update also uses unsuccessful candidates. Hansen's tutorial gives the
  signed-weight update equations in Appendix A. The batched solver shares
  the update rules.
  [Hansen and Ostermeier (2001)](https://doi.org/10.1162/106365601750190398) ·
  [Hansen et al. (2003)](https://doi.org/10.1162/106365603321828970) ·
  [Jastrebski and Arnold (2006)](https://doi.org/10.1109/CEC.2006.1688662) ·
  [Hansen (2016)](https://arxiv.org/abs/1604.00772)
- **Differential evolution.** Uses the `DE/rand/1/bin` strategy for mutation
  and crossover in both serial and batched solvers.
  [Storn and Price (1997)](https://doi.org/10.1023/A:1008202821328)
- **Particle swarm optimization.** Uses personal and global bests, with an
  inertia weight on the previous velocity.
  [Kennedy and Eberhart (1995)](https://doi.org/10.1109/ICNN.1995.488968) ·
  [Shi and Eberhart (1998)](https://doi.org/10.1109/ICEC.1998.699146)

<details>

<summary>BibTeX</summary>

```bibtex
@article{nelder1965simplex,
  author = {Nelder, J. A. and Mead, R.},
  title = {A Simplex Method for Function Minimization},
  journal = {The Computer Journal},
  year = {1965},
  volume = {7},
  number = {4},
  pages = {308--313},
  doi = {10.1093/comjnl/7.4.308}
}

@article{gao2012adaptive,
  author = {Gao, Fuchang and Han, Lixing},
  title = {Implementing the {Nelder--Mead} Simplex Algorithm with Adaptive Parameters},
  journal = {Computational Optimization and Applications},
  year = {2012},
  volume = {51},
  number = {1},
  pages = {259--277},
  doi = {10.1007/s10589-010-9329-3}
}

@article{kirkpatrick1983annealing,
  author = {Kirkpatrick, S. and Gelatt, Jr., C. D. and Vecchi, M. P.},
  title = {Optimization by Simulated Annealing},
  journal = {Science},
  year = {1983},
  volume = {220},
  number = {4598},
  pages = {671--680},
  doi = {10.1126/science.220.4598.671}
}

@article{hansen2001derandomized,
  author = {Hansen, Nikolaus and Ostermeier, Andreas},
  title = {Completely Derandomized Self-Adaptation in Evolution Strategies},
  journal = {Evolutionary Computation},
  year = {2001},
  volume = {9},
  number = {2},
  pages = {159--195},
  doi = {10.1162/106365601750190398}
}

@article{hansen2003rankmu,
  author = {Hansen, Nikolaus and M{\"u}ller, Sibylle D. and Koumoutsakos, Petros},
  title = {Reducing the Time Complexity of the Derandomized Evolution Strategy
             with Covariance Matrix Adaptation ({CMA-ES})},
  journal = {Evolutionary Computation},
  year = {2003},
  volume = {11},
  number = {1},
  pages = {1--18},
  doi = {10.1162/106365603321828970}
}

@inproceedings{jastrebski2006active,
  author = {Jastrebski, G. A. and Arnold, D. V.},
  title = {Improving Evolution Strategies through Active Covariance Matrix Adaptation},
  booktitle = {2006 IEEE Congress on Evolutionary Computation},
  year = {2006},
  pages = {2814--2821},
  doi = {10.1109/CEC.2006.1688662}
}

@misc{hansen2016tutorial,
  author = {Hansen, Nikolaus},
  title = {The {CMA} Evolution Strategy: A Tutorial},
  year = {2016},
  note = {arXiv:1604.00772},
  doi = {10.48550/arXiv.1604.00772}
}

@article{storn1997differential,
  author = {Storn, Rainer and Price, Kenneth},
  title = {Differential Evolution -- A Simple and Efficient Heuristic for
             Global Optimization over Continuous Spaces},
  journal = {Journal of Global Optimization},
  year = {1997},
  volume = {11},
  number = {4},
  pages = {341--359},
  doi = {10.1023/A:1008202821328}
}

@inproceedings{kennedy1995swarm,
  author = {Kennedy, James and Eberhart, Russell},
  title = {Particle Swarm Optimization},
  booktitle = {Proceedings of ICNN'95 -- International Conference on Neural Networks},
  year = {1995},
  volume = {4},
  pages = {1942--1948},
  doi = {10.1109/ICNN.1995.488968}
}

@inproceedings{shi1998inertia,
  author = {Shi, Yuhui and Eberhart, Russell},
  title = {A Modified Particle Swarm Optimizer},
  booktitle = {1998 IEEE International Conference on Evolutionary Computation Proceedings.
               IEEE World Congress on Computational Intelligence},
  year = {1998},
  pages = {69--73},
  doi = {10.1109/ICEC.1998.699146}
}
```

</details>

## Sampling

- **Affine-invariant ensemble sampling.** Uses stretch and walk proposals
  and updates complementary groups of walkers.
  [Goodman and Weare (2010)](https://doi.org/10.2140/camcos.2010.5.65) ·
  [Foreman-Mackey et al. (2013), §2.2](https://doi.org/10.1086/670067)
- **Ensemble slice sampling.** Uses the ensemble to choose slice directions
  and uses stepping out and shrinkage to draw proposals. The global move
  uses mixture-model code adapted from scikit-learn.
  [Karamanis and Beutler (2021)](https://doi.org/10.1007/s11222-021-10038-2) ·
  [Neal (2003)](https://doi.org/10.1214/aos/1056562461) ·
  [Pedregosa et al. (2011)](https://www.jmlr.org/papers/v12/pedregosa11a.html)
- **Hamiltonian Monte Carlo.** Uses a fixed number of leapfrog steps
  and a Metropolis correction.
  [Duane et al. (1987)](https://doi.org/10.1016/0370-2693(87)91197-X) ·
  [Neal (2011)](https://doi.org/10.1201/b10905-6)

<details>

<summary>BibTeX</summary>

```bibtex
@article{goodman2010affine,
  author = {Goodman, Jonathan and Weare, Jonathan},
  title = {Ensemble Samplers with Affine Invariance},
  journal = {Communications in Applied Mathematics and Computational Science},
  year = {2010},
  volume = {5},
  number = {1},
  pages = {65--80},
  doi = {10.2140/camcos.2010.5.65}
}

@article{foremanmackey2013emcee,
  author = {Foreman-Mackey, Daniel and Hogg, David W. and Lang, Dustin and Goodman, Jonathan},
  title = {{emcee}: The {MCMC} Hammer},
  journal = {Publications of the Astronomical Society of the Pacific},
  year = {2013},
  volume = {125},
  number = {925},
  pages = {306--312},
  doi = {10.1086/670067}
}

@article{karamanis2021ensemble,
  author = {Karamanis, Minas and Beutler, Florian},
  title = {Ensemble Slice Sampling: Parallel, Black-Box and Gradient-Free
             Inference for Correlated \& Multimodal Distributions},
  journal = {Statistics and Computing},
  year = {2021},
  volume = {31},
  number = {5},
  note = {Article 61},
  doi = {10.1007/s11222-021-10038-2}
}

@article{neal2003slice,
  author = {Neal, Radford M.},
  title = {Slice Sampling},
  journal = {The Annals of Statistics},
  year = {2003},
  volume = {31},
  number = {3},
  pages = {705--767},
  doi = {10.1214/aos/1056562461}
}

@article{pedregosa2011scikit,
  author = {Pedregosa, Fabian and Varoquaux, Ga{\"e}l and Gramfort, Alexandre
             and Michel, Vincent and Thirion, Bertrand and Grisel, Olivier
             and Blondel, Mathieu and Prettenhofer, Peter and Weiss, Ron
             and Dubourg, Vincent and Vanderplas, Jake and Passos, Alexandre
             and Cournapeau, David and Brucher, Matthieu and Perrot, Matthieu
             and Duchesnay, {\'E}douard},
  title = {Scikit-learn: Machine Learning in {Python}},
  journal = {Journal of Machine Learning Research},
  year = {2011},
  volume = {12},
  number = {85},
  pages = {2825--2830},
  url = {https://www.jmlr.org/papers/v12/pedregosa11a.html}
}

@article{duane1987hybrid,
  author = {Duane, Simon and Kennedy, A. D. and Pendleton, Brian J. and Roweth, Duncan},
  title = {Hybrid {Monte Carlo}},
  journal = {Physics Letters B},
  year = {1987},
  volume = {195},
  number = {2},
  pages = {216--222},
  doi = {10.1016/0370-2693(87)91197-X}
}

@incollection{neal2011hamiltonian,
  author = {Neal, Radford M.},
  title = {{MCMC} Using {Hamiltonian} Dynamics},
  booktitle = {Handbook of {Markov Chain Monte Carlo}},
  editor = {Brooks, Steve and Gelman, Andrew and Jones, Galin L. and Meng, Xiao-Li},
  publisher = {Chapman and Hall/CRC},
  year = {2011},
  pages = {113--162},
  doi = {10.1201/b10905-6}
}
```

</details>
