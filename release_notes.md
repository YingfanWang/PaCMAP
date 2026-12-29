# Release Notes

- Unreleased

  **Breaking:** refitting an estimator no longer reuses the pairs sampled by the previous `fit`
  (#152, thanks @Egbertjing). Reusing them gave wrong embeddings, NaN or crashes when the data changed.
  The pairs sampled by `fit` are now stored in `pair_neighbors_`, `pair_MN_` and `pair_FP_`, and the number
  of neighbors actually used in `n_neighbors_`. The constructor arguments `pair_neighbors`, `pair_MN`,
  `pair_FP` and `n_neighbors` are no longer modified by `fit`. Code that reads `reducer.pair_neighbors`
  after fitting should read `reducer.pair_neighbors_` instead.

  To reuse pairs across hyperparameters, pass them explicitly:
  `PaCMAP(pair_neighbors=r.pair_neighbors_, pair_MN=r.pair_MN_, pair_FP=r.pair_FP_, lr=0.5)`.
  Pairs that index samples outside `X` now raise `ValueError`.

- 0.10.0

  Fix loading saved Voyager-backed PaCMAP and LocalMAP estimators on Windows
  by using Voyager's binary file-object reader (#144, thanks @AHMETHAKANBEZIR1).

  Add `numba_threads` to PaCMAP and LocalMAP for temporarily limiting Numba
  workers during fitting and projection (#143, related to #126, thanks @AHMETHAKANBEZIR1).
  The previous mask is restored on return or error; nearest-neighbor and BLAS settings are unchanged.

  Fix intermediate snapshot selection in PaCMAP and LocalMAP, including longer
  runs and query-only transform histories (#145, thanks @AHMETHAKANBEZIR1).
  Requested snapshot steps are now validated before allocation: empty, non-integer,
  unordered or out-of-range steps raise `ValueError`.

  Add support for user-defined precomputed distance matrices via `distance="precomputed"` for both `PaCMAP` and `LocalMAP` ([12](https://github.com/YingfanWang/PaCMAP/issues/12), thanks @williamsyy). When enabled, the input to `fit`/`fit_transform` is a square `(n_samples, n_samples)` distance matrix instead of a feature matrix. See the `How to use a precomputed distance matrix` section in the README.

- 0.9.0

  Add `Voyager` and `FAISS` backend within the package ([136](https://github.com/YingfanWang/PaCMAP/issues/136) and [94](https://github.com/YingfanWang/PaCMAP/issues/94)) based on the pull request from @Tyrannas in https://github.com/YingfanWang/PaCMAP/pull/137.
  
  Fixed https://github.com/YingfanWang/PaCMAP/issues/127, https://github.com/YingfanWang/PaCMAP/issues/128 for PaCMAP hangs
  
  Improve the normalization to avoid small xmax

- 0.8.0
  Add `LocalMAP` algorithm to release.

- 0.7.6
  Fix the problem that `fit_transform` may hang for low number of samples (issue80).

- 0.7.5
  Remove `setuptools` as dependency.

- 0.7.4
  Fix the problem that `sample_FP_pair` and `sample_FP_pair_deterministic` may create
  FP pairs on NN.

- 0.7.3

  Fix the problem when the sample size is smaller than the number of neighbors,
  PaCMAP will crash without proper error report. Now the PaCMAP will reduce the
  number of neighbors and generate a warning message.

- 0.7.2

  Fix the problem in using user-provided initialization, as well as discrepancy
  between documentation and code in default `n_neighbors` parameter.

- 0.7.1

  Update the required `numba` version to `numba >= 0.57`.

- 0.7.0

  Now officially supports the `save` and `load` methods.
  `pacmap.save(reducer, common_prefix)` will save the PaCMAP instance (and the AnnoyIndex if `save_tree=True`) to the location specified by the `common_prefix`. The PaCMAP instance will be named as `{common_prefix}.pkl` and the Annoy Index will be named as `{common_prefix}.ann`. Similarly, `pacmap.load(common_prefix)` loads the saved PaCMAP instance.

- 0.6.0

  Now officially supports the `transform` feature. The transform operation is useful for projecting a new dataset into an existing embedded space. **In the current version of implementation, the `transform` method will treat the input as an additional dataset, which means the same point could be mapped into a different place.**

- 0.5.0
  
  Now support setting `random_state` when creating `pacmap.PaCMAP` instances for better reproducibility.

  Fix the default initialization to `PCA` to resolve inconsistency between code and description.

  **Setting the `random_state` will affect the numpy random seed in your local environment. However, you may still get different results even if the `random_state` parameter is set to be the same. This is because numba parallelization makes some of the functions undeterministic.** That being said, fixing the random state will always give you the same set of pairs and initialization, which ensure the difference is minimal.

- 0.4.1

  Now the default value for `n_neighbors` is 10. To enable automatic parameter selection, please set it to `None`.

- 0.4
  
  Now supports user-specified nearest neighbor pairs. See section `How to use user-specified nearest neighbor` below.

  The `fit` function and the `fit_transform` function now has an extra parameter `save_pairs` that decides whether the pairs sampled in this run will be saved to save time for reproducing experiments with other hyperparameters (default to `True`).

- 0.3
  
  Now supports user-specified matrix as initialization through `init` parameter. The matrix must be an numpy ndarray with the shape (N, 2).
- 0.2
  
  Adding adaptive default value for `n_neighbors`: for large datasets with sample size N > 10000, the default value will be set to 10 + 15 * (log10(N) - 4), rounding to the nearest integer.
- 0.1

  Initial Release
