# SRGAN-CKAN — Stage 14 research closure report

**Status:** Exploratory research milestone; not a final benchmark or a claim of architectural superiority.  
**Date:** 2026-12-09  
**Branch:** `feature/ckan-variable-degree`  
**Consolidated code and metrics:** `2561f28` (before this report)  
**Historical reference:** `df37c4c`

## 1. Research objectives

The research investigates whether convolutional operators with trainable univariate B-spline functions can improve super-resolution, and whether assigning different spline degrees to residual blocks offers a useful accuracy–cost trade-off under limited computational resources. Stages 11–14 focused on numerical correctness, computational feasibility and exploratory learning behavior. Variable-degree superiority has not yet been established.

## 2. Historical implementation audit

Static inspection of the root source tree at `df37c4c` identifies the following generator path:

`main.py → Generator → KAN_Conv2d → F.unfold → _KANProjector → nn.Conv1d(kernel_size=1) → reshape`.

`KAN/KAN_Conv2d.py` assigns `_KANProjector` to the attribute `KAN_NM`; the attribute name does not imply an instance of the class of that name. The projector performs an affine map on each extracted patch. The historical generator defaults to 16 residual blocks, 64 internal channels, InstanceNorm, PReLU after residual addition, two PixelShuffle stages for ×4 and a final Tanh. Its convolutional operators are affine, but the network as a whole is nonlinear.

The separate `KANLinearNS_FactorizedLinear` class constructs a base matrix from a weighted sum of fixed matrices, applies SiLU, and adds `einsum('bi,oij->bo', x, spline_weight)` before LayerNorm. The latter contraction sums the coefficient index without evaluating a spline basis. Its grid is not directly evaluated in `forward`. This class is not on the identified default generator path. The nested source tree additionally lacks the `_pair` import in its convolution module; the root tree is the reference for this audit.

These findings concern the inspected commit, not every historical implementation. The exact source and checkpoint provenance of the thesis experiments remains unresolved. Historical metrics must not be attributed to this affine implementation or to genuine spline operators without further evidence.

## 3. Mathematical formulation

Let a flattened local patch be $z\in\mathbb R^D$, where $D=C_{in}k_Hk_W$, and let $O=C_{out}$. The historical operator is

$$y_o=b_o+\sum_{i=1}^D A_{oi}z_i.$$

With correct patch extraction and matching padding, stride and dilation, reshaping $A$ into a convolution kernel gives the same cross-correlation as `nn.Conv2d` in exact arithmetic. Banded extraction is a memory strategy, not a new function class.

The unused historical factorized class has base matrix $W=\sum_{j,k}a_{jk}M_{jk}$ and effective linear coefficient $\widetilde S_{oi}=\sum_r S_{oir}$. Its pre-normalization map is $W^T\operatorname{SiLU}(z)+\widetilde S z$. The coefficient index does not introduce distinct spline basis functions. A low-dimensional matrix span does not necessarily imply low matrix rank.

The current spline projector instead evaluates

$$y_o=b_o+\sum_i\left[w_{oi}\operatorname{SiLU}(z_i)+\sum_{r=1}^{G+d}c_{oir}B_{r,d}(z_i)\right].$$

Here $G$ is the number of grid intervals and $d$ the polynomial degree. For a complete spline basis of degree at least one, affine functions can be represented on the spline domain. This does not imply global inclusion on the real line: the current spline branch is zero outside its fixed support, [-1,1].

The affine projector has constant local Jacobian $A$. The current projector has input-dependent entries $w_{oi}\operatorname{SiLU}'(z_i)+\sum_r c_{oir}B'_{r,d}(z_i)$ wherever differentiable. This motivates activation-support and gradient diagnostics, but does not establish a causal explanation for observed training behavior.

For a biased projector, parameter counts are $DO+O$ (affine) and $DO(1+G+d)+O$ (dense spline). At G=8, d=3 the latter is approximately 12 times larger for equal dimensions. The dense spline contraction scales as O(BLD O(G+d)) for batch B and L output positions, in addition to basis evaluation. Local mathematical support alone does not make a dense implementation sparse.

## 4. Current implementation

The Stage 14 exploratory generator uses 64 internal channels, four residual blocks with two CKAN operators each, a 9×9 initial operator, a 3×3 post-residual operator with a feature skip, two 3×3 CKAN/PixelShuffle ×2 stages and a final 9×9 CKAN with Tanh. There are 13 CKAN operators. The exploratory configuration uses no normalization, post-residual PReLU, degree 3 throughout, grid size 8, fixed clamped knots and no global bicubic skip. Variable-degree configuration is implemented but the reported Stage 14 learning probes use uniform degree.

## 5. Computational optimization

The optimized basis backend precomputes knot-denominator reciprocals. Basis evaluation uses FP32 in the mixed-precision path; the spline contraction is performed with autocast disabled. Spatial bands and projector chunks limit intermediate sizes. The exploratory settings use 8192 spatial positions per band target and 64 rows per projector chunk. Non-reentrant checkpointing is available for residual segments, the final operator and individual projector chunks. Chunk checkpointing is optional and trades recomputation for reduced retained activations.

Earlier exploratory backward passes encountered CUDA out-of-memory errors. With granular checkpointing, the four-block HR128 experiment completed 100 steps with approximately 538 MiB peak PyTorch allocated memory and 4.3 s/step. These are observed run-specific values, not total GPU process memory or a controlled speedup estimate.

## 6. Numerical validation

The pre-consolidation regression suite reported **74 passed in 2.73 s**, with no failures or skips reported. The six granular checkpoint tests separately passed in 2.09 s. Coverage includes basis properties, CPU/CUDA backend equivalence, gradients, FP32/BF16 checkpoint equivalence, banded convolution, linear-reference equivalence to Conv2d, nonlinearity of the spline branch, generator backend integration and degree assignment. Full-generator granular-checkpoint equivalence remains a separate desirable test. Passing tests establish correctness within their tested conditions, not reconstruction quality.

## 7. Exploratory learning results

The exploratory runs used ×4 degradation, MSE, Adam at 1e-4, BF16 autocast and small fixed image subsets (32 training and four validation images). Validation used deterministic patches. Bicubic downsampling used align_corners=False without antialiasing, followed by clamping. The alternative antialiased degradation was inspected but not adopted for these comparisons. The four-patch bicubic mean PSNR was 32.161 dB. RGB PSNR is used in these probes; it must not be compared directly with historical Y-channel metrics.

| Run | Initial PSNR (dB) | Step 100 PSNR (dB) | Approx. peak allocated MiB |
|---|---:|---:|---:|
| HR64, four blocks | 11.887 | 13.997 | 359 |
| HR128, four blocks | 11.951 | 15.021 | 538 |

The HR128 trajectory was nonmonotonic (step 40: 15.847 dB; step 70: 14.012 dB). Short runs are not convergence studies. Qualitative outputs showed color errors and periodic patterns.

Fixed-patch overfitting was used as a capacity/optimization probe, not a generalization test. The sky patch reached approximately 42.025 dB after 200 steps versus bicubic 44.077 dB. The lion-fur patch improved from 11.213 to 23.779 dB after 200 steps versus bicubic 20.327 dB, a local gain of 3.452 dB. The latter demonstrates fitting of that particular patch, not recovery of unseen image details.

### Full-image inference

Tiled inference used LR tiles of 128 with halo 32. The following RGB PSNR values refer to the original tensor-based evaluation, rounded to three decimals.

| Training run | Evaluation image | SR PSNR | Bicubic PSNR |
|---|---|---:|---:|
| Exploratory HR128 | Palace | 13.222 | 22.739 |
| Sky patch | Palace | 9.950 | 22.739 |
| Fur patch | Lion | 16.438 | 24.074 |
| Fur patch | Palace | 11.217 | 22.739 |
| Sky patch | Lion | 4.693 | 24.074 |

The fur-trained model transferred some input-dependent structure but exhibited strong color bias and artifacts. The sky-trained model produced nearly constant outputs. The full lion image includes the fur training patch; this is not an independent held-out test. Cross-image tests are limited to the reported examples. Direct/tiled probe differences ranged from zero to approximately 0.00411 maximum absolute difference; exact equivalence was not established for all checkpoints and the cause is unresolved.

## 8. Global error analysis

For PNG RGB values in [0,1], the channel-averaged MSE decomposes into squared mean bias and centered spatial error:

$$\mathrm{MSE}=\frac13\sum_c[(\mu_{s,c}-\mu_{h,c})^2+\mathbb E((s_c-\mu_{s,c})-(h_c-\mu_{h,c}))^2].$$

An oracle correction adds the HR–SR mean difference per channel. It uses ground truth and is a diagnostic, not a deployable SR method.

| Run / image | PNG PSNR | Bias fraction of MSE | Oracle PSNR (clipped) |
|---|---:|---:|---:|
| Exploratory / palace | 13.221 | 26.69% | 14.578 |
| Sky / palace | 9.950 | 44.14% | 12.479 |
| Fur / lion | 16.438 | 33.85% | 18.232 |
| Fur / palace | 11.217 | 56.46% | 14.829 |
| Sky / lion | 4.693 | 87.74% | 13.808 |

Mean correction did not close the gap to bicubic. Sky-trained outputs retained less than 0.14% of HR variance on average across channels for both images. Correlation alone can be misleading when output variance is extremely small. The remaining error includes contrast and spatial mismatch; it is not exclusively high-frequency error. A further per-channel decomposition is $(\mu_s-\mu_h)^2+(\sigma_s-\sigma_h)^2+2\sigma_s\sigma_h(1-\rho)$ when correlation is defined.

## 9. Limitations and reproducibility

- No controlled CNN-versus-CKAN learning comparison or variable-degree superiority test has been completed.
- The short training runs and single-patch probes do not establish convergence or generalization.
- Historical checkpoint provenance, train/validation disjointness and dataset split identity require verification.
- Normalization, depth, degradation, training budget and metric definitions must be matched before comparing historical and current results.
- Activation support, periodic artifacts and tiled numerical discrepancies remain subjects for investigation, not established causal mechanisms.
- The recorded environment below is the consolidation environment; exact environment provenance for each earlier run must be checked against its logs.
- Generated PNGs, checkpoints and large profiling traces are excluded from Git. Their independent backup and checksum verification have not been confirmed in the supplied consolidation log. Git alone cannot reproduce those artifacts.

## 10. Research transition

Preserve the current implementation and experimental evidence without rollback or history rewriting. Refactor in a new branch from the consolidated milestone. Separate mathematical operators, model construction, training, diagnostics and experiment configurations. Keep behavior-preserving refactoring separate from architectural changes and rerun regression tests after each change.

## 11. Future experimental design

Use a common generator scaffold with selectable conventional Conv2d, affine unfold projector, uniform-degree CKAN and variable-degree CKAN. First validate affine weight-transfer equivalence and matched training protocols. Then compare hybrid and full CKAN placements as a separate factor. Compare degree profiles such as [3,3,3,3], [1,2,3,4] and [4,3,2,1] with fixed external degrees. Include parameter-matched and compute-budget comparisons, multiple seeds, identical degradation and splits, and consistent RGB/Y metric definitions. Degree controls polynomial smoothness and basis count; it does not directly assign spatial frequency bands. Spectral and Jacobian diagnostics remain pending. Any global bicubic skip or normalization change should be a separate ablation, not an unrecorded modification of the baseline.

## Appendix A — Consolidation environment

| Component | Recorded value |
|---|---|
| Platform | Linux-7.3.7-zen1-1-zen-x86_64-with-glibc2.44 |
| Python | 3.12.3 |
| PyTorch | 2.8.0.dev20250603+cu126 (nightly) |
| CUDA runtime | 12.6 |
| cuDNN | 90501 (9.5.1) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| BF16 supported | True |
| pytest | 9.1.1 (regression log) |

## Appendix B — Git traceability

| Commit | Description |
|---|---|
| df37c4c | Historical source reference |
| d0b2847 | Backend numerical and integration tests |
| 93f1c7b | Benchmarking, profiling and divergence tools |
| 82ddaeb | 100-step trajectories and Adam states |
| 428e8d6 | Symmetric functional equivalence |
| 440c919 | Granular gradient checkpointing |
| b1a5f6a | Granular checkpointing equivalence tests |
| 6711e9e | Training and diagnostic utilities |
| 2561f28 | Experimental metrics consolidation |

## Appendix C — Evidence locations

Paths are relative to the repository root; excluded artifacts may exist only in local storage or a separate backup.

- `tests/test_checkpoint_chunks_equivalence.py`, `tests/test_checkpoint_conv_equivalence.py`
- `tools/train_ckan_exploratory.py`, `tools/train_ckan_overfit.py`, `tools/evaluate_full_image.py`
- `tools/diagnose_data_pipeline.py`, `tools/diagnose_activations.py`, `tools/diagnose_global_error.py`
- `benchmark_results/stage13_functional/`
- `benchmark_results/stage14_checkpoint_4blocks_100/`, `benchmark_results/stage14_checkpoint_hr128_100/`
- `benchmark_results/stage14_overfit_sample01/`, `benchmark_results/stage14_overfit_sample03/`
- `benchmark_results/stage14_full_image_probe/`, `benchmark_results/stage14_full_image_overfit_200/`, `benchmark_results/stage14_full_image_overfit_sample03/`
- `benchmark_results/stage14_cross_sample01_lion/`, `benchmark_results/stage14_cross_sample03_palace/`
- `benchmark_results/stage14_global_error/global_error.csv`

This milestone records the implementation and exploratory findings, not a final validation of the research hypothesis.
