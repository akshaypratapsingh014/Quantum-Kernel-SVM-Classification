# Interview guide: Quantum Kernel SVM project

Use this to prepare, not to read out. Rewrite answers in your own words. If you cannot explain a
sentence, go back to the phase that produced it and re-run the code until you can.

---

## 1. The 5-minute explanation

**Minute 1: the question.** "I wanted to know whether a support vector machine with a quantum
kernel can match or beat a classical SVM, and to measure it fairly. A kernel is a similarity
function. A quantum kernel encodes each data point into a quantum state with a circuit and uses
the overlap between two states as the similarity."

**Minute 2: the pipeline.** "I built it in stages: a data pipeline that scales features to
[0, pi] because they become rotation angles; a tuned classical SVM baseline; quantum feature
maps in Qiskit; kernel matrices that I checked are symmetric, have a unit diagonal and are
positive semi-definite; then QSVC. I verified that Qiskit's QSVC and scikit-learn's SVC on a
precomputed quantum kernel give identical predictions."

**Minute 3: the fair comparison.** "My first QSVC was 18 to 24 points worse than the classical
SVM. The fix was not quantum at all: the feature scale controls the kernel's bandwidth. I then
tuned both sides by cross-validation on the training set only, ran 10 seeds, and tested the
paired differences with a Wilcoxon test."

**Minute 4: the findings.** "Tuned QSVC matched the classical SVM, within about 2 points, but
never beat it significantly. Cross-validation mostly chose the non-entangling Z feature map, whose
kernel is classically computable, so I found no evidence of a quantum advantage. I also saw
exponential concentration: with 12 qubits and the default scale the average kernel value was
about 4 in 10,000, so the matrix is nearly the identity."

**Minute 5: noise, cost and limits.** "With finite shots the kernel matrix becomes indefinite;
depolarizing gate noise mostly rescaled the kernel in my small circuits. Pairwise kernels need
O(n^2) circuits. The limits are that this is simulation, on small datasets, with small test sets.
Next I would try trainable or projected kernels, which are designed to avoid concentration."

---

## 2. Questions you should expect, with answer outlines

**Why didn't QSVC beat the classical SVM?**
Because on these datasets there is no structure a classical kernel misses, and the quantum kernel
had to be tuned to even match it. Untuned, the ZZ map at scale 1.0 produces a nearly
identity-like kernel (mean off-diagonal value about 0.08 on the 4-qubit datasets), so the SVM
cannot generalise. Tuned, it reaches parity. Parity is the honest result; I did not see an
advantage and the data is not designed to show one.

**What is exponential concentration?**
For expressive feature maps, kernel values between random points concentrate around a constant
that shrinks like 2^-n, with variance that also shrinks exponentially. Then the kernel matrix is
effectively the identity, and resolving the tiny differences would need exponentially many
measurement shots. In my experiment the mean off-diagonal value went from 0.29 at 2 qubits to
0.0004 at 12 qubits at scale 1.0.

**Why scale the features to [0, pi]?**
Features enter the circuit as rotation angles, which are periodic. If values span many periods,
very different inputs map to the same angle, and the kernel becomes jagged. A bounded range keeps
the encoding one-to-one. The extra "scale" factor then tunes the bandwidth.

**Why fit the scaler on the training set only?**
Fitting on all the data lets information about the test set leak into training. The test score
would then be optimistic.

**What does the ZZ feature map actually do?**
Per repetition: a Hadamard puts each qubit in superposition, a phase rotation by 2x encodes each
feature, and then for each connected pair a CX-phase-CX block applies a phase 2(pi - x_i)(pi - x_j).
That last term is a product of two features, so the map encodes feature interactions through
entanglement.

**Why did cross-validation pick the Z map, and why does that matter?**
The Z map has no entangling gates, so its kernel is a product of one-qubit terms,
cos^2(x_i - x'_i), computable classically. If the best quantum model is classically simulable,
it cannot support a quantum-advantage claim. Here it was chosen in 36 of 40 cases.

**How did you make the comparison fair?**
Same data, preprocessing, splits and seeds; both sides tuned by 5-fold CV on the training set
only; the test set used once for the CV-chosen model; 10 seeds; mean +/- std; paired Wilcoxon
test. I also reported the untuned QSVC separately so the effect of tuning is visible.

**Why a Wilcoxon test, and why 10 seeds?**
The scores are paired (same data per seed) and not clearly normal, so a non-parametric paired
test is appropriate. With only 5 seeds, the smallest possible two-sided p-value is 0.0625, so
significance would be impossible; 10 seeds allows p down to about 0.002.

**Is your quantum kernel really "quantum" if you simulate it?**
The kernel is defined by a quantum circuit and computed exactly by simulation. The values are
what an ideal noise-free quantum computer would estimate in the limit of infinite shots. The
simulation shortcut (n state vectors, then a matrix product) is not available on real hardware,
where each entry has to be estimated from measurements, which is why I also ran the pair-by-pair
method and the noise study.

**What changes on real hardware?**
Finite shots (error falls as 1/sqrt(shots); my estimated kernel was not positive semi-definite
in every finite-shot run), gate and readout errors (the signal shrinks with circuit depth; in my
2-qubit test the slope fell from 1.0 to 0.59 at a 10% two-qubit error rate), and O(n^2)
circuits for n training points.

**Why is positive semi-definiteness important?**
An SVM's optimisation problem is convex only for a PSD kernel matrix. A noisy estimate can have
negative eigenvalues. Qiskit's `enforce_psd` clips them; in my tests that did not reliably help.

**What would you do next?**
Trainable feature maps and projected quantum kernels (designed to avoid concentration); data with
quantum-favourable structure; noise mitigation; fake IBM backends; a larger scale search.

**What are the weaknesses of your study?**
Simulation only; small, classically easy datasets; small test sets (30 to 60 points, so one
point is 1.7 to 3.3 percentage points); limited search grid; simplified noise model; the noise
study used 2 qubits, 60 samples, 3 seeds.

---

## 3. Things not to claim

* "Quantum is better" or "I achieved quantum advantage." You did not.
* That the noise results generalise to deep circuits. They were shallow and tiny.
* That the scale-sweep table's best numbers are final results. They were picked using test
  accuracy and are descriptive only. The cross-validated table is the honest one.
* That alignment predicts accuracy. The correlation was moderate and about zero on moons.

---

## 4. Self-check before an interview

You should be able to do each of these without notes:

1. Draw the ZZ feature map circuit for 2 qubits and say what each gate does.
2. Explain why the diagonal of the kernel is 1 and why K is symmetric and PSD.
3. Explain why the statevector method needs n simulations but the pair-by-pair method needs
   n(n-1)/2 circuits, and why only the second works on hardware.
4. State, from your own results, the accuracy gap before and after tuning, and the main reason.
5. Say what a 2^-n kernel value means for the number of shots needed.
6. Explain why the Wilcoxon test needs enough seeds.
7. Point to one result in the repository that surprised you and explain it.

If you used AI assistance for code or documentation, say so honestly if asked, and be ready to
explain and modify every part yourself. Understanding is what the interview is testing.
