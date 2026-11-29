# Response-Orthogonal Residual Consolidation

**Research status:** proposed method with an executable decomposition core and a local dynamics assay. It is not a claim of established originality, converged PPO improvement, safety certification or hardware transfer.

The question is whether a learned residual produces a closed-loop behavior that an interpretable controller family cannot reproduce. This differs from asking whether its action values can be fitted by a simple function.

## The gap in action orthogonality

Consider a local two-input response map `y = 5 u1 + u2`. A neural correction `(0, 1)` is orthogonal in action space to a simple controller using only `u1`. Nevertheless, the simple command `(0.2, 0)` produces the same output, within the same unit action bound. Action orthogonality leaves a behavioral redundancy that the dynamics make visible.

The proposed mechanism measures this redundancy in **finite-horizon closed-loop response space**. It then transfers reproducible behavior to a simple controller, retains the unexplained correction, and tests whether the neural branch can be removed.

## 1. Policy family and measured response

Let the current policy be `pi`, a neural correction direction be `r(s)`, and a fixed interpretable family be `B(s)c`. Parameters and basis scaling are declared before probing. The composed policy has one shared action saturation after all branches are summed.

For each dynamics configuration `m` and sealed initial scenario `i`, define a finite-horizon response `F_mi(pi)`: a vector of normalized continuous task observations over time. For balance, the prototype uses horizontal projected gravity, horizontal root displacement and horizontal body velocity. It does not fit an entire state vector indiscriminately.

Collect paired, small perturbation rollouts and estimate:

\[
v_{mi}=\left.\frac{\partial F_{mi}(\pi+\epsilon r)}{\partial\epsilon}\right|_0,
\qquad
D_{mi,j}=\left.\frac{\partial F_{mi}(\pi+\epsilon B_j)}{\partial\epsilon}\right|_0.
\]

Each rollout applies feedback at every step; these are closed-loop policy derivatives, not one-step actuator derivatives. Stack the blocks with declared positive weights to obtain `v`, `D` and `W`. The local derivative assay uses equal model/case weights and fixed physical normalizers, not fitted test weights.

## 2. Response-space division of labor

\[
c^*=\arg\min_c\|v-Dc\|_W^2,
\qquad d=v-Dc^*.
\]

Without rank truncation or additional coefficient constraints:

\[
D^\top Wd=0,
\qquad
\|v\|_W^2=\|Dc^*\|_W^2+\|d\|_W^2.
\]

**Proof.** Whiten the system using the positive square root of `W`; ordinary least squares projects the whitened target onto the column space of the whitened matrix. The normal equation gives orthogonality, which eliminates the cross term in the squared norm. Full column rank makes coefficients unique; otherwise the fitted response is unique and the pseudoinverse selects the minimum-norm coefficients. Truncated SVD gives orthogonality only to its retained numerical subspace.

Define the local unexplained response fraction:

\[
\eta=\frac{\|d\|_W^2}{\|v\|_W^2}.
\]

A vanishing denominator is reported as unresolved. A small `eta` means local reproducibility by the declared controller family on measured cases. It is not proof that a neural controller is globally unnecessary. Pooled projection does not ensure that every dynamics configuration has a small error; report each block separately.

## 3. Preserve the full policy while absorbing simple behavior

For a policy `pi = pi_base + B w + r`, update the representation as

\[
w^+=w+c^*,\qquad r^+(s)=r(s)-B(s)c^*.
\]

The composed pre-saturation action is pointwise identical for every state. Applying the same final saturation therefore preserves the full action too. This exact algebraic preservation requires no accurate dynamics model. **Clipping the two branches separately breaks it.** Individual branch magnitudes need not satisfy the old bound; the composed correction must retain the original bound.

In floating-point execution, separate addition and subtraction may also introduce cancellation error. The implementation therefore uses a canonical total: retain the original neural-policy total directly while the full branch is active, and materialize the simple controller only after an accepted pruning decision. `response_integrity` compares naive and canonical execution in paired real-dynamics rollouts.

This reparameterization alone cannot improve the policy. The actual intervention is **validated pruning**: test the absorbed simple controller without `r+` on held-out cases, and delete the neural branch only if predeclared performance / quiet-stability criteria pass. Otherwise keep it. The method can simplify a trained policy without assuming that every neural component is useful.

## 4. A local pruning-error statement

Write the response as a function of finite-dimensional policy perturbation parameters `z`, with teacher direction `a=(1,0)` and simple direction `b=(0,c*)`. Suppose this map is differentiable with an `L`-Lipschitz Jacobian throughout the two perturbation segments. Taylor's theorem gives

\[
\|F(\epsilon a)-F(\epsilon b)\|_W
\le |\epsilon|\,\|d\|_W
+\frac{L\epsilon^2}{2}\bigl(1+\|c^*\|_2^2\bigr).
\]

**Proof.** Expand both responses around zero. Their linear difference is `epsilon d`. Each Taylor remainder is bounded by `L/2` times the squared perturbation norm; use the triangle inequality. Coordinates and scaling are fixed, so `L` is coordinate dependent. A continuous cost that is `K`-Lipschitz in the measured response inherits `K` times this bound.

The statement is local and conditional. Contact changes, stick-slip, saturation and termination may invalidate differentiability. Binary success is not a Lipschitz function of a short response trace, so no success or fall-prevention certificate follows. Finite differences approximate derivatives and add estimation error; the stated theorem is about exact derivatives, not a numerical guarantee for the robot assay.

## 5. Candidate learning loop

1. Train a bounded residual using the existing task target and failure event. Hold the control reference and total action / effort bounds fixed.
2. Probe neural and simple-controller directions on a separate calibration bank.
3. Split the response, absorb the explainable part without changing the complete policy, and freeze all coefficients.
4. Validate both the complete and pruned policies. Retain the neural branch unless actual held-out performance supports removal.
5. Recalibrate after material policy or state-distribution changes. If further learning is needed, test a fresh bounded neural branch around the improved simple reference.

The implemented `response_refine` uses nonlinear calibration at scales 0.25/0.5/1, a model-wise squared relative response-error limit of 0.1 and task-quality limits. It freezes its selection before fresh stronger-push Genesis and independent MuJoCo tests. MuJoCo is not used for fitting or selection. If the gate declines pruning, guarded evaluation explicitly aliases the unchanged teacher; that is not evidence of compression.

Step 5 is a proposed extension of the implemented consolidation program. The implementation supplies projection algebra, an existing-actor local assay, nonlinear pruning selection, canonical execution checks and frozen cross-engine evaluation; it does **not** implement a modified PPO optimizer or establish training benefits. Reparameterization must not change the policy halfway through a PPO rollout/update batch; optimizer state and likelihood bookkeeping require dedicated integration.

## 6. Implemented prototype

- `algorithms/response_orthogonal.py`: positive-weight response projection, numerical rank reporting, unexplained response fraction and action-preserving split.
- `ghrl response_study`: paired real Genesis rollouts around a fixed exported actor, action-space and response-space fits, frozen coefficients and independent-case validation.
- Four interpretable directions: symmetric ankle-pitch offset, symmetric hip-pitch offset, ankle-pitch feedback from projected gravity, and ankle-pitch feedback from pitch rate.
- Two Genesis actuator configurations: nominal explicit PD and explicit PD with two physics-step command delay / a speed envelope. **These are not two simulation engines.**
- Separate calibration and validation seeds, eight scenarios each, 30 N / 0.12 s pushes and a 2 s horizon. These are low-force response assays, not the benchmark's recovery-success test.
- Raw response arrays, actor hash, configuration, source snapshot and frozen coefficient hash are retained. A failed probe aborts the local derivative assay and preserves available evidence.

```bash
ghrl response_study --actor <export>/policy.pt \
  --output outputs/response_orthogonal
```

## 7. Originality boundary and closest work

| Existing line | Already established | Proposed distinction to test |
|---|---|---|
| [Kon et al., ACC 2022](https://arxiv.org/abs/2201.03308) | Projection-based separation of a physical feedforward model and neural augmentation | Split policy behavior using finite-horizon **closed-loop response derivatives**, with an unchanged full-policy transfer and explicit pruning test |
| [Györök et al., L4DC 2025](https://proceedings.mlr.press/v283/gyorok25a.html) | Orthogonal regularization for nonlinear model augmentation | A control-policy decomposition and measured necessity criterion, rather than identification of a physical dynamics model |
| [DAWN, ICML 2026](https://proceedings.mlr.press/v306/ma26s.html) | Base-transition warmup and critic normalization for residual value learning | Controller-family response equivalence and neural-branch consolidation; warmup or normalization is not claimed as new |
| [CROSSER](https://z0ngqing.github.io/publication/crosser/) | Cross-simulator inverse-dynamics inconsistencies used for training | A shared controller-family response fit with per-model pruning errors; ordinary multi-engine training is not claimed as new |
| Policy distillation / controller reduction | Replacing complex policies with simpler approximations | Local response-space division plus exact full-action preservation before deciding whether the neural branch can be removed |

The pseudoinverse, orthogonality identity, Taylor bound and distillation concept are established mathematics / methods. The candidate contribution is their **specific behavioral decomposition and tested use in residual control**. Targeted searches did not establish an identical method, but that is not proof of novelty. Review full closest papers and citation neighborhoods before a submission claim.

## 8. Falsifiable experimental plan

Compare strong PD, tuned simple feedback, ordinary residual PPO, action-space orthogonal residual and response-space decomposition/consolidation. Use identical reward, network capacity, total action permissions, effort limits, training seeds and physical test cases. Charge all probing and optimization interactions to the sample budget and report wall-clock cost.

The primary questions are whether pruning preserves held-out performance better than action matching, whether retained neural behavior brings gains beyond the simple family, and whether consolidation improves learning under an equal total interaction budget. Report full-horizon recovery and quiet stability separately from response imitation error.

Use Genesis and independently replayed MuJoCo as separate models only after a matching response adapter is implemented. A claimed engine-held-out result requires another untouched engine or a separate sealed dynamics family; using both engines for fitting does not make either one held out. Repeat across controller families, horizons, probe magnitudes, seeds and model shifts. Negative or non-smooth results invalidate the corresponding benefit claim rather than justify changing the metric after validation.
