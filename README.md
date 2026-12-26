
AKSHAY PRATAP SINGH

# Introduction->
In One sentence
I built a reproducible experiment that tests whether a Support Vector Machine whose similarity
function is computed by a quantum circuit can beat a classical SVM, and I measured honestly when it
works, why it fails when it does, and what it costs.

# Main purpose
• Learning and research purpose. Practise the full quantum machine learning (QML) research
workflow: encode data into quantum states, build a kernel, train a QSVC, compare it fairly, and
analyse the result.
• Scientific purpose. Test the claim "quantum kernels help" under a fair protocol. Many QML demos
compare a tuned quantum model against an untuned classical one; this project removes that bias.
• Engineering purpose. Deliver a modular, tested, seeded and documented pipeline that anyone can
rerun with one command.







# Quantum Kernel SVM Classification: a careful comparison with classical SVMs

A study of **Quantum Support Vector Classification (QSVC)**: a support vector machine whose
kernel is computed from a parameterised quantum circuit. The goal is not to claim a quantum
advantage but to measure, under a fair protocol, *when* a quantum kernel works, *why* it
fails when it does, and *what it costs*.

Stack: Python 3.10, Qiskit 2.6.3, Qiskit Aer 0.17.2, Qiskit Machine Learning 0.9.1,
scikit-learn, NumPy, SciPy, pandas, Matplotlib. All quantum computations are **simulations**
(no real quantum hardware was used).

---

## 1. Key findings

1. **An untuned QSVC performs badly; a tuned one matches the classical SVM.** With the common
   default (ZZ feature map, 2 repetitions, features in [0, pi]), QSVC scores 0.70 to 0.80 across
   four datasets, 18 to 24 points below a tuned classical SVM. After tuning the feature scale,
   map and repetitions by cross-validation (Z + ZZ search), it comes within about 0 to 2 points of
   the classical SVM; the ZZ-only variant is up to 4.5 points behind (Section 5.1).
2. **No quantum advantage was found.** Across 4 datasets and 10 seeds, no paired difference
   between tuned QSVC and the best classical SVM was significant at p < 0.05 in QSVC's favour.
   The one significant difference (moons, ZZ-only QSVC, p = 0.004) is *against* QSVC.
3. **The winning "quantum" kernel was mostly not entangling.** Cross-validation chose the
   non-entangling Z feature map in 36 of 40 cases. That kernel is a product over features and
   can be evaluated classically, so these results do not support a quantum-specific benefit.
4. **Feature scale acts as the kernel bandwidth and dominates everything** (Section 5.3).
5. **Exponential concentration is reproduced.** With features scaled to [0, pi], the mean
   off-diagonal kernel value drops from 0.29 (2 qubits) to 0.0004 (12 qubits), following the
   2^-n value of a random state. The kernel becomes nearly the identity matrix and stops being
   informative (Section 5.4).
6. **Noise:** finite measurement shots degrade accuracy gradually and make the kernel matrix
   indefinite; depolarizing gate noise mostly rescales the kernel and barely changed accuracy
   for the small circuits tested (Section 5.5).
7. **Cost:** computing the kernel pair by pair needs O(n^2) circuits; classical simulation
   cost grows exponentially with qubits (Section 5.6).

---

## 2. Background

**Kernel SVM.** An SVM classifies using a kernel k(x, x'), a similarity between two data points
that equals an inner product in some feature space. Training needs only the matrix of kernel
values between training points; prediction needs the kernel between a test point and the
training points.

**Quantum feature map.** A circuit U(x) encodes a data point x into a quantum state
|phi(x)> = U(x)|0...0>. One qubit is used per feature.

**Fidelity quantum kernel.**

    k(x, x') = | <phi(x) | phi(x')> |^2

On hardware this is estimated by running U(x') followed by U(x) inverted and measuring the
probability of the all-zeros outcome. In simulation it can be computed exactly.

**Feature maps used** (Qiskit 2.x function names `z_feature_map`, `zz_feature_map`):

* **Z map:** Hadamard then a phase rotation by 2x on each qubit; no entanglement. Its kernel
  factorises into a product of one-qubit terms, cos^2(x_i - x'_i).
* **ZZ map:** the same, plus pairwise entangling blocks (CX, phase, CX) with phase
  2(pi - x_i)(pi - x_j). Entanglement is `linear` (neighbours) in the main experiments.

---

## 3. Methodology (pipeline)

| Phase | Step | Code |
|---|---|---|
| 1 | Reproducible data preparation | `data/loader.py`, `data/check_data.py` |
| 2 | Tuned classical SVM baseline (linear, poly, RBF) | `classical/svm_baseline.py` |
| 3 | Quantum feature maps and circuit sizes | `quantum/feature_maps.py` |
| 4 | Quantum kernel matrices, validity checks | `quantum/kernels.py` |
| 5 | QSVC (scikit-learn precomputed kernel + Qiskit `QSVC`) | `quantum/qsvc.py` |
| 6 | Fair comparison, 10 seeds, statistical test | `experiments/compare.py` |
| 7 | Kernel analysis: scale, alignment, spectrum, concentration | `experiments/kernel_analysis.py` |
| 8 | Noise study: shots, gate and readout noise | `experiments/noise_study.py` |
| 9 | Scaling study | `experiments/scaling.py` |

---

## 4. Experimental setup

**Datasets** (binary classification, small enough for simulation):

| Dataset | Description | Features (= qubits) | Train / test |
|---|---|---|---|
| moons | `make_moons`, noise 0.2 | 2 | 140 / 60 |
| circles | `make_circles`, noise 0.1, factor 0.5 | 2 | 140 / 60 |
| iris | versicolor vs virginica | 4 | 70 / 30 |
| breast_cancer | 200-sample stratified subset, PCA to 4 features | 4 | 140 / 60 |

**Preprocessing (fitted on the training set only, to avoid leakage):** stratified train/test
split (70/30) -> standardisation -> PCA where needed -> min-max scaling to [0, pi], because the
features are used as rotation angles. A global *feature scale* factor (0.05 to 1.0) is applied
afterwards in the quantum models.

**Fair-comparison protocol.**

* Identical data, splits and seeds for every model; 10 seeds (each seed changes the sampled data
  and the split).
* Both sides are tuned by 5-fold stratified cross-validation on the training set only.
  Classical: kernel in {linear, poly, RBF} plus C, gamma, degree. Quantum: map in {Z, ZZ},
  repetitions in {1, 2}, feature scale in {0.25, 0.5, 1.0}, plus C.
* The test set is used once, for the model that cross-validation selected. No model is chosen
  by test score.
* Statistics: mean +/- standard deviation over seeds; paired two-sided Wilcoxon signed-rank test.

**Kernel computation.** Main method: exact statevector (n state simulations, then K = |A A^dagger|^2).
It agrees with Qiskit's pair-by-pair `FidelityQuantumKernel` to about 1e-11 and is about 200x
faster. Qiskit's method is used where hardware behaviour matters (noise study, scaling study).

---

## 5. Results

### 5.1 Classical vs quantum (test accuracy, mean +/- std over 10 seeds)

| Model | moons | circles | iris | breast_cancer |
|---|---|---|---|---|
| Classical RBF (tuned) | 0.965 +/- 0.029 | 0.985 +/- 0.017 | 0.957 +/- 0.032 | 0.947 +/- 0.020 |
| Classical best (CV-chosen kernel) | 0.965 +/- 0.029 | 0.985 +/- 0.017 | 0.960 +/- 0.034 | 0.945 +/- 0.027 |
| QSVC default (ZZ, reps 2, scale 1.0) | 0.752 +/- 0.071 | 0.800 +/- 0.084 | 0.780 +/- 0.077 | 0.702 +/- 0.046 |
| QSVC tuned, ZZ map only | 0.920 +/- 0.057 | 0.982 +/- 0.018 | 0.953 +/- 0.039 | 0.928 +/- 0.022 |
| QSVC tuned, Z + ZZ search | 0.952 +/- 0.036 | 0.992 +/- 0.012 | 0.940 +/- 0.034 | 0.945 +/- 0.034 |

![comparison](figures/comparison_bars.png)

Paired difference, quantum minus best classical (10 seeds):

| Dataset | Quantum model | Mean diff | Wins / ties / losses | Wilcoxon p |
|---|---|---|---|---|
| moons | ZZ only | -0.045 | 0 / 1 / 9 | 0.004 |
| moons | Z + ZZ | -0.013 | 1 / 4 / 5 | 0.188 |
| circles | ZZ only | -0.003 | 1 / 6 / 3 | 0.625 |
| circles | Z + ZZ | +0.007 | 5 / 4 / 1 | 0.219 |
| iris | ZZ only | -0.007 | 3 / 4 / 3 | 0.719 |
| iris | Z + ZZ | -0.020 | 1 / 4 / 5 | 0.156 |
| breast_cancer | ZZ only | -0.017 | 2 / 3 / 5 | 0.078 |
| breast_cancer | Z + ZZ | 0.000 | 2 / 6 / 2 | 1.000 |

The Z feature map was chosen by cross-validation in 36 of 40 (dataset, seed) cases
(breast_cancer 10/10, circles 10/10, iris 8/10, moons 8/10).

### 5.2 Kernel validity (ZZ, reps 2, scale 1.0, seed 42)

All four quantum kernel matrices are symmetric, have a unit diagonal and are positive
semi-definite. Their mean off-diagonal values are 0.283 (moons), 0.357 (circles), 0.084 (iris)
and 0.089 (breast_cancer). On the 4-qubit datasets the matrix is close to the identity, and the
untuned QSVC performs poorly there. A Qiskit `QSVC` and scikit-learn `SVC(kernel="precomputed")`
gave identical predictions on moons and iris, confirming QSVC is an SVM on a quantum kernel.

### 5.3 Feature scale is the kernel bandwidth

Test accuracy (mean over 5 seeds) as a function of feature scale, for breast_cancer, ZZ reps 2:
0.933 at scale 0.05, 0.910 at 0.2, 0.863 at 0.5, 0.703 at 1.0. For circles with the Z map, a very
small scale (0.05) gives 0.537 (chance), because the kernel becomes nearly constant. So accuracy
is an inverted U in scale: too wide and the kernel is identity-like, too narrow and it is
constant. This is the same trade-off as `gamma` in a classical RBF kernel.
(These sweep numbers are descriptive; the honest selection results are those in 5.1.)

![scale sweep](figures/analysis_scale_sweep.png)

Centered kernel-target alignment correlates only moderately with test accuracy (about +0.5 on
circles, iris and breast_cancer, about 0 on moons), so it is a rough guide, not a substitute for
cross-validation. The eigenvalue spectra show a flat (identity-like) spectrum at scale 1.0 on
breast_cancer that decays toward the classical RBF spectrum as the scale is reduced. A 2-qubit
kernel has rank at most 4^2 = 16, visible as a cut-off in the moons spectrum.

![spectrum](figures/analysis_spectrum.png)

### 5.4 Exponential concentration

On random data in [0, pi]^n, mean off-diagonal kernel value (ZZ, reps 2):

| Qubits | scale 1.0 | scale 0.1 |
|---|---|---|
| 2 | 0.286 | 0.763 |
| 4 | 0.082 | 0.349 |
| 6 | 0.0205 | 0.214 |
| 8 | 0.0055 | 0.085 |
| 10 | 0.0014 | 0.055 |
| 12 | 0.0004 | 0.029 |

At scale 1.0 the values track 2^-n, the value for random states; a smaller scale slows but does
not stop the decay.

![concentration](figures/analysis_concentration.png)

### 5.5 Noise

*Finite shots* (ZZ, reps 1, scale 0.3; 5 seeds): kernel error falls as 1/sqrt(shots).

| Shots | moons | breast_cancer |
|---|---|---|
| exact | 0.950 | 0.940 |
| 16384 | 0.940 | 0.927 |
| 1024 | 0.940 | 0.910 |
| 64 | 0.903 | 0.893 |
| 16 | 0.890 | 0.863 |

The noisy kernel was not positive semi-definite in 100% of finite-shot runs (smallest
eigenvalue about -0.06 even at 16384 shots). Projecting onto the closest PSD matrix did not help
reliably.

*Gate and readout noise* (Aer depolarizing model, moons, 2 qubits, 60 samples, 3 seeds):
accuracy stayed at 0.91 to 0.93 for two-qubit error rates from 0 to 0.1, while the noisy kernel
was approximately `slope x K_exact + offset`, with the slope falling from 1.00 to 0.59. A global
rescale and shift is largely absorbed by an SVM. This used shallow 2-qubit circuits and only 18
test points per seed, so it should not be extrapolated to deeper circuits, where the signal
shrinks exponentially with gate count.

![noise](figures/noise_study.png)

### 5.6 Scaling

* Pair-by-pair Qiskit kernel time grows as **n^2.03** in the number of training samples (one
  circuit per pair of points: n(n-1)/2 circuits); the statevector method grows as n^0.97.
* Time per extra qubit: x1.72 (Qiskit pair-by-pair) and x1.33 (statevector) in the measured
  range; both grow exponentially in principle because a state has 2^n amplitudes.
* Full entanglement needs quadratically many two-qubit gates (132 at 12 qubits, vs 22 for linear).
* Breast cancer reduced to n PCA features (mean of 3 seeds):

| Qubits | Classical RBF | QSVC (scale tuned by CV) | QSVC (fixed scale 1.0) |
|---|---|---|---|
| 2 | 0.906 | 0.917 | 0.878 |
| 4 | 0.967 | 0.967 | 0.761 |
| 8 | 0.967 | 0.956 | 0.644 |
| 12 | 0.978 | 0.917 | 0.622 |

![scaling](figures/scaling_study.png)

---

## 6. Discussion

The central lesson is methodological. A naive QSVC looks far worse than a classical SVM, but most
of the gap is a hyper-parameter problem: the feature scale sets the kernel's bandwidth, and the
default scale makes the kernel too narrow (almost the identity matrix). Once the scale is tuned,
the quantum kernel is competitive. This also shows why comparing an untuned quantum model with a
tuned classical one is misleading.

The second lesson is about where the performance comes from. The best cross-validated models
were mostly the non-entangling Z map, whose kernel is a product of cosines and can be computed
classically. The entangling ZZ map did not help on these low-dimensional, classically easy
datasets (and was significantly worse on moons). These results are consistent with the
literature: a quantum kernel is only useful when the data has structure that a classical kernel
cannot capture, and with generic feature maps it tends to concentrate as the number of qubits
grows.

Finally, practical costs compound: O(n^2) circuits for pairwise kernel estimation, shot noise
that makes the estimated matrix indefinite, and, on hardware, gate noise that shrinks the signal
as circuits get deeper.

---

## 7. Limitations

* **Simulation only.** No real hardware; the noise model is a simple depolarizing/readout model.
* **Small, classically easy datasets** (<= 200 samples, <= 4 features in the main comparison).
  This cannot show or rule out quantum advantage on other data.
* **Small test sets** (30 to 60 points): one test point is 1.7% to 3.3% accuracy, so differences
  of a few points are within noise. Seeds change the data sample too, so standard deviations
  combine data and split variability.
* **Limited search spaces:** two feature maps, two repetition counts, three scales in the main
  comparison, linear entanglement only. The qubit-scaling study picked the smallest scale in its
  grid at 12 qubits, so a wider grid might do slightly better.
* **Noise study scale:** Part B used 2 qubits, 60 samples and 3 seeds.
* Results show absence of evidence for an advantage here, not evidence of absence in general.

---

## 8. Future work

* Trainable feature maps (`QuantumKernelTrainer`) and projected quantum kernels, which are
  designed to avoid concentration.
* Data with quantum-favourable structure (for example the Havlicek et al. synthetic dataset),
  and datasets with more features.
* Noise mitigation (error-aware kernel correction) and larger noise studies on deeper circuits.
* Runs on real or fake IBM backends (`qiskit_ibm_runtime.fake_provider`) with transpilation to
  native gates.
* Other entanglement patterns and Pauli feature maps (for example `['Y', 'ZZ']`).

---

## 9. Reproducing the results

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

`run_all.ps1` runs every step in order and regenerates all CSV files in `results/` and all
figures in `figures/`. Individual steps can also be run with `python -m <module>`, for example
`python -m experiments.compare`. Everything is seeded, so numbers should reproduce exactly on the
same library versions (small differences are possible across versions).

---

## 10. Project structure

```
Quantum_ML/
|-- data/            loader.py, check_data.py, plot_datasets.py
|-- classical/       svm_baseline.py
|-- quantum/         feature_maps.py, kernels.py, qsvc.py
|-- experiments/     compare.py, kernel_analysis.py, noise_study.py, scaling.py
|-- results/         CSV result tables
|-- figures/         all plots
|-- cache/           saved kernel matrices (regenerated; not tracked)
|-- run_all.ps1      reproduce everything
|-- requirements.txt
`-- README.md, INTERVIEW_GUIDE.md
```

---

## 11. References

Please verify each citation (authors, venue, year) before submitting.

1. V. Havlicek et al., "Supervised learning with quantum-enhanced feature spaces", *Nature* 567, 209 (2019).
2. M. Schuld and N. Killoran, "Quantum machine learning in feature Hilbert spaces", *Phys. Rev. Lett.* 122, 040504 (2019).
3. H.-Y. Huang et al., "Power of data in quantum machine learning", *Nature Communications* 12, 2631 (2021).
4. S. Thanasilp et al., "Exponential concentration in quantum kernel methods", arXiv:2208.11060.
5. R. Shaydulin and S. Wild, "Importance of kernel bandwidth in quantum machine learning", arXiv:2111.05451.
6. C. Cortes, M. Mohri, A. Rostamizadeh, "Algorithms for learning kernels based on centered alignment", *JMLR* 13 (2012).
7. Qiskit and Qiskit Machine Learning documentation; scikit-learn documentation.
