from functools import wraps
from numbers import Integral
import datetime
import logging
import math
import os
import time
import pickle as pkl
from typing import Optional

import numba
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.utils.validation import check_is_fitted
from sklearn import preprocessing

# Mandatory FAISS import (default backend)
import faiss

# Optional imports for annoy and voyager
try:
    from annoy import AnnoyIndex
except ImportError:
    AnnoyIndex = None

try:
    import voyager
except ImportError:
    voyager = None

# Optional: nearest neighbors on the GPU of Apple silicon Macs
try:
    import mlx.core as mx
    import mlxvs
except ImportError:
    mlxvs = None

global _RANDOM_STATE
_RANDOM_STATE = None

logger = logging.getLogger(__name__)


@numba.njit("f4(f4[:])", cache=True)
def l2_norm(x):
    """
    L2 norm of a vector.
    """
    result = 0.0
    for i in range(x.shape[0]):
        result += x[i] ** 2
    return np.sqrt(result)


@numba.njit("f4(f4[:],f4[:])", cache=True)
def euclid_dist(x1, x2):
    """
    Euclidean distance between two vectors.
    """
    result = 0.0
    for i in range(x1.shape[0]):
        result += (x1[i] - x2[i]) ** 2
    return np.sqrt(result)


@numba.njit("f4(f4[:],f4[:])", cache=True)
def manhattan_dist(x1, x2):
    """
    Manhattan distance between two vectors.
    """
    result = 0.0
    for i in range(x1.shape[0]):
        result += np.abs(x1[i] - x2[i])
    return result


@numba.njit("f4(f4[:],f4[:])", cache=True)
def angular_dist(x1, x2):
    """
    Angular (i.e. cosine) distance between two vectors.
    """
    x1_norm = np.maximum(l2_norm(x1), 1e-20)
    x2_norm = np.maximum(l2_norm(x2), 1e-20)
    result = 0.0
    for i in range(x1.shape[0]):
        result += x1[i] * x2[i]
    return np.sqrt(2.0 - 2.0 * result / x1_norm / x2_norm)


@numba.njit("f4(f4[:],f4[:])", cache=True)
def hamming_dist(x1, x2):
    """
    Hamming distance between two vectors.
    """
    result = 0.0
    for i in range(x1.shape[0]):
        if x1[i] != x2[i]:
            result += 1.0
    return result


@numba.njit(cache=True)
def calculate_dist(x1, x2, distance_index):
    if distance_index == 0:  # euclidean
        return euclid_dist(x1, x2)
    elif distance_index == 1:  # manhattan
        return manhattan_dist(x1, x2)
    elif distance_index == 2:  # angular
        return angular_dist(x1, x2)
    elif distance_index == 3:  # hamming
        return hamming_dist(x1, x2)


@numba.njit("i4[:](i4,i4,i4[:],i4)", nogil=True, cache=True)
def sample_FP(n_samples, maximum, reject_ind, self_ind):
    """Sample `n_samples` samples from `maximum` points, excluding the `reject_ind` points."""
    result = np.empty(n_samples, dtype=np.int32)
    for i in range(n_samples):
        reject_sample = True
        while reject_sample:
            j = np.random.randint(maximum)
            if j == self_ind:
                continue
            for k in range(i):
                if j == result[k]:
                    break
            else:
                for k in range(reject_ind.shape[0]):
                    if j == reject_ind[k]:
                        break
                else:
                    reject_sample = False
        result[i] = j
    return result


@numba.njit("i4[:,:](f4[:,:],f4[:,:],i4[:,:],i4)", parallel=True, nogil=True, cache=True)
def sample_neighbors_pair(X, scaled_dist, nbrs, n_neighbors):
    n = X.shape[0]
    pair_neighbors = np.empty((n * n_neighbors, 2), dtype=np.int32)

    for i in numba.prange(n):
        scaled_sort = np.argsort(scaled_dist[i])
        for j in numba.prange(n_neighbors):
            pair_neighbors[i*n_neighbors + j][0] = i
            pair_neighbors[i*n_neighbors + j][1] = nbrs[i][scaled_sort[j]]
    return pair_neighbors


@numba.njit("i4[:,:](i4,f4[:,:],f4[:,:],i4[:,:],i4)", parallel=True, nogil=True, cache=True)
def sample_neighbors_pair_basis(n_basis, X, scaled_dist, nbrs, n_neighbors):
    '''Sample Nearest Neighbor pairs for additional data.'''
    n = X.shape[0]
    pair_neighbors = np.empty((n * n_neighbors, 2), dtype=np.int32)

    for i in numba.prange(n):
        scaled_sort = np.argsort(scaled_dist[i])
        for j in numba.prange(n_neighbors):
            pair_neighbors[i*n_neighbors + j][0] = n_basis + i
            pair_neighbors[i*n_neighbors + j][1] = nbrs[i][scaled_sort[j]]
    return pair_neighbors


@numba.njit("i4[:](i4,i4,i4[:])", nogil=True, cache=True)
def _sample_MN_candidates(n, i, previous):
    # The anchor and the mid-near points already chosen for it are excluded.
    # Sampling without replacement cannot draw more than the remaining pool.
    count = min(6, n - 1 - previous.size)
    if count < 2:
        raise ValueError("A mid-near pair requires at least two remaining candidates.")
    return sample_FP(count, n, previous, i)


@numba.njit("i4[:,:](f4[:,:],i4,i4)", nogil=True, cache=True)
def sample_MN_pair(X, n_MN, option=0):
    '''Sample Mid Near pairs.'''
    n = X.shape[0]
    pair_MN = np.empty((n * n_MN, 2), dtype=np.int32)
    for i in numba.prange(n):
        for j in range(n_MN):
            sampled = _sample_MN_candidates(
                n, i, pair_MN[i * n_MN:i * n_MN + j, 1]
            )
            dist_list = np.empty(sampled.size, dtype=np.float32)
            for t in range(sampled.shape[0]):
                dist_list[t] = calculate_dist(
                    X[i], X[sampled[t]], distance_index=option)
            min_dic = np.argmin(dist_list)
            dist_list = np.delete(dist_list, [min_dic])
            sampled = np.delete(sampled, [min_dic])
            picked = sampled[np.argmin(dist_list)]
            pair_MN[i * n_MN + j][0] = i
            pair_MN[i * n_MN + j][1] = picked
    return pair_MN


@numba.njit("i4[:,:](f4[:,:],i4,i4,i4)", nogil=True, cache=True)
def sample_MN_pair_deterministic(X, n_MN, random_state, option=0):
    '''Sample Mid Near pairs using the given random state.'''
    n = X.shape[0]
    pair_MN = np.empty((n * n_MN, 2), dtype=np.int32)
    for i in numba.prange(n):
        for j in range(n_MN):
            # Shifting the seed to prevent sampling the same pairs
            np.random.seed(random_state + i * n_MN + j)
            sampled = _sample_MN_candidates(
                n, i, pair_MN[i * n_MN:i * n_MN + j, 1]
            )
            dist_list = np.empty(sampled.size, dtype=np.float32)
            for t in range(sampled.shape[0]):
                dist_list[t] = calculate_dist(
                    X[i], X[sampled[t]], distance_index=option)
            min_dic = np.argmin(dist_list)
            dist_list = np.delete(dist_list, [min_dic])
            sampled = np.delete(sampled, [min_dic])
            picked = sampled[np.argmin(dist_list)]
            pair_MN[i * n_MN + j][0] = i
            pair_MN[i * n_MN + j][1] = picked
    return pair_MN


@numba.njit("i4[:,:](f4[:,:],i4)", nogil=True, cache=True)
def sample_MN_pair_precomputed(dist_matrix, n_MN):
    '''Sample Mid Near pairs using a precomputed distance matrix.'''
    n = dist_matrix.shape[0]
    pair_MN = np.empty((n * n_MN, 2), dtype=np.int32)
    for i in numba.prange(n):
        for j in range(n_MN):
            sampled = _sample_MN_candidates(
                n, i, pair_MN[i * n_MN:i * n_MN + j, 1]
            )
            dist_list = np.empty(sampled.size, dtype=np.float32)
            for t in range(sampled.shape[0]):
                dist_list[t] = dist_matrix[i, sampled[t]]
            min_dic = np.argmin(dist_list)
            dist_list = np.delete(dist_list, [min_dic])
            sampled = np.delete(sampled, [min_dic])
            picked = sampled[np.argmin(dist_list)]
            pair_MN[i * n_MN + j][0] = i
            pair_MN[i * n_MN + j][1] = picked
    return pair_MN


@numba.njit("i4[:,:](f4[:,:],i4,i4)", nogil=True, cache=True)
def sample_MN_pair_deterministic_precomputed(dist_matrix, n_MN, random_state):
    '''Sample Mid Near pairs from a precomputed distance matrix using the given random state.'''
    n = dist_matrix.shape[0]
    pair_MN = np.empty((n * n_MN, 2), dtype=np.int32)
    for i in numba.prange(n):
        for j in range(n_MN):
            # Shifting the seed to prevent sampling the same pairs
            np.random.seed(random_state + i * n_MN + j)
            sampled = _sample_MN_candidates(
                n, i, pair_MN[i * n_MN:i * n_MN + j, 1]
            )
            dist_list = np.empty(sampled.size, dtype=np.float32)
            for t in range(sampled.shape[0]):
                dist_list[t] = dist_matrix[i, sampled[t]]
            min_dic = np.argmin(dist_list)
            dist_list = np.delete(dist_list, [min_dic])
            sampled = np.delete(sampled, [min_dic])
            picked = sampled[np.argmin(dist_list)]
            pair_MN[i * n_MN + j][0] = i
            pair_MN[i * n_MN + j][1] = picked
    return pair_MN


@numba.njit("i4[:,:](f4[:,:],i4[:,:],i4,i4)", parallel=True, nogil=True, cache=True)
def sample_FP_pair(X, pair_neighbors, n_neighbors, n_FP):
    '''Sample Further pairs.'''
    n = X.shape[0]
    pair_FP = np.empty((n * n_FP, 2), dtype=np.int32)
    for i in numba.prange(n):
        FP_index = sample_FP(
            n_samples=n_FP,
            maximum=n,
            reject_ind=pair_neighbors[i * n_neighbors:(i + 1) * n_neighbors, 1],
            self_ind=i
        )
        for k in numba.prange(n_FP):
            pair_FP[i*n_FP + k][0] = i
            pair_FP[i*n_FP + k][1] = FP_index[k]
    return pair_FP


@numba.njit("i4[:,:](f4[:,:],i4[:,:],i4,i4,i4)", parallel=True, nogil=True, cache=True)
def sample_FP_pair_deterministic(X, pair_neighbors, n_neighbors, n_FP, random_state):
    '''Sample Further pairs using the given random state.'''
    n = X.shape[0]
    pair_FP = np.empty((n * n_FP, 2), dtype=np.int32)
    for i in numba.prange(n):
        np.random.seed(random_state + i)
        FP_index = sample_FP(
            n_samples=n_FP,
            maximum=n,
            reject_ind=pair_neighbors[i * n_neighbors:(i + 1) * n_neighbors, 1],
            self_ind=i
        )
        for k in numba.prange(n_FP):
            pair_FP[i*n_FP + k][0] = i
            pair_FP[i*n_FP + k][1] = FP_index[k]
    return pair_FP


@numba.njit("f4[:,:](f4[:,:],f4[:],i4[:,:])", parallel=True, nogil=True, cache=True)
def scale_dist(knn_distance, sig, nbrs):
    '''Scale the distance'''
    n, num_neighbors = knn_distance.shape
    scaled_dist = np.zeros((n, num_neighbors), dtype=np.float32)
    for i in numba.prange(n):
        for j in numba.prange(num_neighbors):
            scaled_dist[i, j] = knn_distance[i, j] ** 2 / \
                sig[i] / sig[nbrs[i, j]]
    return scaled_dist


@numba.njit("void(f4[:,:],f4[:,:],f4[:,:],f4[:,:],f4,f4,f4,i4)", parallel=True, nogil=True, cache=True)
def update_embedding_adam(Y, grad, m, v, beta1, beta2, lr, itr):
    '''Update the embedding with the gradient'''
    n, dim = Y.shape
    lr_t = lr * math.sqrt(1.0 - beta2 ** (itr + 1)) / (1.0 - beta1 ** (itr + 1))
    for i in numba.prange(n):
        for d in numba.prange(dim):
            m[i][d] += (1 - beta1) * (grad[i][d] - m[i][d])
            v[i][d] += (1 - beta2) * (grad[i][d]**2 - v[i][d])
            Y[i][d] -= lr_t * m[i][d]/(math.sqrt(v[i][d]) + 1e-7)


@numba.njit("f4[:,:](f4[:,:],i4[:,:],i4[:,:],i4[:,:],f4,f4,f4)", parallel=True, nogil=True, cache=True)
def pacmap_grad(Y, pair_neighbors, pair_MN, pair_FP, w_neighbors, w_MN, w_FP):
    '''Calculate the gradient for pacmap embedding given the particular set of weights.'''
    n, dim = Y.shape
    grad = np.zeros((n + 1, dim), dtype=np.float32)
    y_ij = np.empty(dim, dtype=np.float32)
    loss = np.zeros(4, dtype=np.float32)
    # NN
    for t in range(pair_neighbors.shape[0]):
        i = pair_neighbors[t, 0]
        j = pair_neighbors[t, 1]
        d_ij = 1.0
        for d in range(dim):
            y_ij[d] = Y[i, d] - Y[j, d]
            d_ij += y_ij[d] ** 2
        loss[0] += w_neighbors * (d_ij / (10. + d_ij))
        w1 = w_neighbors * (20. / (10. + d_ij) ** 2)
        for d in range(dim):
            grad[i, d] += w1 * y_ij[d]
            grad[j, d] -= w1 * y_ij[d]
    # MN
    for tt in range(pair_MN.shape[0]):
        i = pair_MN[tt, 0]
        j = pair_MN[tt, 1]
        d_ij = 1.0
        for d in range(dim):
            y_ij[d] = Y[i][d] - Y[j][d]
            d_ij += y_ij[d] ** 2
        loss[1] += w_MN * d_ij / (10000. + d_ij)
        w = w_MN * 20000. / (10000. + d_ij) ** 2
        for d in range(dim):
            grad[i, d] += w * y_ij[d]
            grad[j, d] -= w * y_ij[d]
    # FP
    for ttt in range(pair_FP.shape[0]):
        i = pair_FP[ttt, 0]
        j = pair_FP[ttt, 1]
        d_ij = 1.0
        for d in range(dim):
            y_ij[d] = Y[i, d] - Y[j, d]
            d_ij += y_ij[d] ** 2
        loss[2] += w_FP * 1. / (1. + d_ij)
        w1 = w_FP * 2. / (1. + d_ij) ** 2
        for d in range(dim):
            grad[i, d] -= w1 * y_ij[d]
            grad[j, d] += w1 * y_ij[d]
    grad[-1, 0] = loss.sum()
    return grad


@numba.njit("f4[:,:](f4[:,:],i4[:,:],f4)", parallel=True, nogil=True, cache=True)
def pacmap_grad_fit(Y, pair_XP, w_neighbors):
    '''Calculate the gradient for pacmap embedding given the particular set of weights.'''
    n, dim = Y.shape
    grad = np.zeros((n+1, dim), dtype=np.float32)
    y_ij = np.empty(dim, dtype=np.float32)
    loss = np.zeros(4, dtype=np.float32)
    # For case where extra samples are added to the dataset
    for tx in range(pair_XP.shape[0]):
        i = pair_XP[tx, 0]
        j = pair_XP[tx, 1]
        d_ij = 1.0
        for d in range(dim):
            y_ij[d] = Y[i, d] - Y[j, d]
            d_ij += y_ij[d] ** 2
        loss[3] += w_neighbors * (d_ij/(10. + d_ij))
        w1 = w_neighbors * (20./(10. + d_ij) ** 2)
        # w1 = 1. * 2./(1. + d_ij) ** 2 # original formula
        for d in range(dim):
            # just compute the gradient for new point
            grad[i, d] += w1 * y_ij[d]
        #    grad[j, d] += w1 * y_ij[d]

    grad[-1, 0] = loss.sum()
    return grad


def _limit_numba_threads(method):
    """Temporarily mask Numba workers in the calling thread, including on errors."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        threads = getattr(self, "numba_threads", None)
        if threads is None:
            return method(self, *args, **kwargs)
        if isinstance(threads, bool) or not isinstance(threads, Integral) or threads < 1:
            raise ValueError("numba_threads must be a positive integer or None.")
        previous = numba.get_num_threads()
        # Numba validates the upper bound against its configured worker pool.
        numba.set_num_threads(int(threads))
        try:
            return method(self, *args, **kwargs)
        finally:
            numba.set_num_threads(previous)
    return wrapped


def _validate_intermediate_snapshots(snapshots, num_iters_total):
    """Require ordered integer steps so every allocated snapshot is recorded."""
    snapshots = np.asarray(snapshots)
    if (snapshots.ndim != 1 or snapshots.size == 0
            or snapshots.dtype.kind not in "iu"):
        raise ValueError("intermediate_snapshots must be a nonempty sequence of integer steps.")
    if (snapshots[0] < 0 or snapshots[-1] > num_iters_total
            or np.any(snapshots[1:] <= snapshots[:-1])):
        raise ValueError("intermediate_snapshots must be strictly increasing steps "
                         "between 0 and the total number of iterations.")
    return snapshots


def find_weight(w_MN_init, itr, *, num_iters):
    '''Find the corresponding weight given the index of an iteration'''
    (phase_1_iters, phase_2_iters, _) = num_iters

    if itr < phase_1_iters:
        w_MN = (1 - itr/phase_1_iters) * w_MN_init + itr/phase_1_iters * 3.0
        w_neighbors = 2.0
        w_FP = 1.0
    elif itr < phase_1_iters + phase_2_iters:
        w_MN = 3.0
        w_neighbors = 3
        w_FP = 1
    else:
        w_MN = 0.0
        w_neighbors = 1.
        w_FP = 1.
    return w_MN, w_neighbors, w_FP


def preprocess_X(X, distance, apply_pca, verbose, seed, high_dim, low_dim):
    '''Preprocess a dataset.
    '''
    if distance == "precomputed":
        # X is already an (n, n) distance matrix. No scaling, centering or PCA
        # should be applied to it, and there is no tsvd transformer to fit.
        print_verbose(
            "distance='precomputed': X is treated as a distance matrix; "
            "skipping normalization and PCA.", verbose)
        return X, False, None, 0, 0, 0
    tsvd = None
    pca_solution = False
    if distance != "hamming" and high_dim > 100 and apply_pca:
        xmin = 0  # placeholder
        xmax = 0  # placeholder
        xmean = np.mean(X, axis=0)
        X -= xmean
        tsvd = TruncatedSVD(n_components=100, random_state=seed)
        X = tsvd.fit_transform(X)
        pca_solution = True
        print_verbose("Applied PCA, the dimensionality becomes 100", verbose)
    else:
        xmin = np.min(X)
        X -= xmin
        xmax = np.max(X)
        X /= xmax
        xmean = np.mean(X, axis=0)
        X -= xmean
        tsvd = PCA(n_components=low_dim, random_state=seed)  # for init only
        tsvd.fit(X)
        print_verbose("X is normalized", verbose)
    return X, pca_solution, tsvd, xmin, xmax, xmean


def preprocess_X_new(X, distance, xmin, xmax, xmean, tsvd, apply_pca, verbose):
    '''Preprocess a new dataset, given the information extracted from the basis.
    '''
    _, high_dim = X.shape
    if distance != "hamming" and high_dim > 100 and apply_pca:
        X -= xmean  # original xmean
        X = tsvd.transform(X)
        print_verbose(
            "Applied PCA, the dimensionality becomes 100 for new dataset.", verbose)
    else:
        X -= xmin
        X /= xmax
        X -= xmean
        print_verbose("X is normalized.", verbose)
    return X


def distance_to_option(distance='euclidean'):
    '''A helper function that translates distance metric to int options.
    Such a translation is useful for numba acceleration.
    '''
    if distance == 'euclidean':
        option = 0
    elif distance == 'manhattan':
        option = 1
    elif distance == 'angular':
        option = 2
    elif distance == 'hamming':
        option = 3
    else:
        raise NotImplementedError('Distance other than euclidean, manhattan,' +
                                  'angular or hamming is not supported')
    return option


def print_verbose(msg, verbose, **kwargs):
    if verbose:
        print(msg, **kwargs)


def generate_extra_pair_basis(basis,
                              X,
                              n_neighbors,
                              tree,
                              distance='euclidean',
                              verbose=True,
                              knn_backend='faiss'
                              ):
    '''Generate pairs that connects the extra set of data to the fitted basis.
    '''
    npr, dimp = X.shape

    assert (basis is not None or tree is not None), "If the index is not cached, the original dataset must be provided."

    # Build the tree again if not cached
    if tree is None:
        n, dim = basis.shape
        assert dimp == dim, "The dimension of the original dataset is different from the new one's."
        
        if knn_backend == 'annoy':
            if AnnoyIndex is None:
                raise ImportError("knn_backend='annoy' requested, but annoy is not installed.")
            tree = AnnoyIndex(dim, metric=distance)
            if _RANDOM_STATE is not None:
                tree.set_seed(_RANDOM_STATE)
            for i in range(n):
                tree.add_item(i, basis[i, :])
            tree.build(20)
        
        elif knn_backend == 'faiss':
            if faiss is None:
                raise ImportError("faiss is not installed.")
            
            if _RANDOM_STATE is not None:
                faiss.omp_set_num_threads(1)
            if distance == "euclidean":
                # For Faiss, we typically use HNSW for approx search
                tree = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_L2) # 32 links per node
                tree.add(basis)
            elif distance == "angular":
                tree = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                basis_norm = basis.copy()
                faiss.normalize_L2(basis_norm)
                tree.add(basis_norm)
            elif distance == "manhattan":
                tree = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_L1)
                tree.add(basis)
            else:
                raise NotImplementedError(f"Faiss backend does not support {distance} metric in this implementation.")

        elif knn_backend == 'voyager':
            if _RANDOM_STATE is not None:
                logger.warning("Using Voyager with random state: Current implementation may not be fully deterministic.")
            if voyager is None:
                raise ImportError("voyager is not installed.")
            if distance == "euclidean":
                metric = voyager.Space.Euclidean
            elif distance == "angular":
                metric = voyager.Space.Cosine
            else:
                 raise NotImplementedError(f"Voyager backend does not support {distance} metric in this implementation.")
            tree = voyager.Index(metric, num_dimensions=dim, random_seed=_RANDOM_STATE if _RANDOM_STATE is not None else 1)
            if _RANDOM_STATE is not None:
                tree.add_items(basis,num_threads=1)
            else:
                tree.add_items(basis)

        elif knn_backend == 'mlxvs':
            if mlxvs is None:
                raise ImportError("knn_backend='mlxvs' requested, but mlxvs is not installed.")
            tree = mlxvs.CagraIndex.build(
                _mlxvs_rows(basis, distance), min(32, n - 1), _mlxvs_metric(distance)
            )
            

        else:
            raise ValueError(f"Unknown knn_backend: {knn_backend}")
    
    # If tree was passed or built, we can query it now
    # Check if tree is Annoy, Faiss, or Voyager object to handle query appropriately
    # Note: If tree is passed in, we assume it matches the expected backend logic or object type.
    
    # Check tree type to determine query method if knn_backend isn't strictly relied upon for the object type
    # But for simplicity, we rely on knn_backend flag or object type.
    
    is_annoy = AnnoyIndex is not None and isinstance(tree, AnnoyIndex)
    is_faiss = isinstance(tree, faiss.Index)
    is_voyager = voyager and isinstance(tree, voyager.Index)
    is_mlxvs = mlxvs is not None and isinstance(tree, mlxvs.CagraIndex)
    
    # Determine 'n' (number of items in basis)
    if is_annoy:
        n = tree.get_n_items()
    elif is_faiss:
        n = tree.ntotal
    elif is_voyager:
        n = tree.num_elements
    elif is_mlxvs:
        n = len(tree)
    else:
        # Fallback if tree was reconstructed locally above, n is defined
        pass 

    if n - 1 < n_neighbors:
        logger.warning("Sample size is smaller than n_neighbors. "
                       "n_neighbors will be reduced.")
    n_neighbors_extra = min(n_neighbors + 50, n - 1)
    n_neighbors = min(n_neighbors, n - 1)
    
    nbrs = np.zeros((npr, n_neighbors_extra), dtype=np.int32)
    knn_distances = np.empty((npr, n_neighbors_extra), dtype=np.float32)

    if is_annoy or (not is_faiss and not is_voyager and knn_backend == 'annoy'):
        for i in range(npr):
            nbrs[i, :], knn_distances[i, :] = tree.get_nns_by_vector(
                X[i, :], n_neighbors_extra, include_distances=True)
    
    elif is_faiss or knn_backend == 'faiss':
        if distance == "angular":
             X_query = X.copy()
             faiss.normalize_L2(X_query)
             D, I = tree.search(X_query, n_neighbors_extra)
             # Clamp D to be at most 1.0 to avoid nan
             D = np.minimum(D, 1.0)
             # D is cosine similarity. Convert to angular distance sqrt(2(1-cos))
             knn_distances = np.sqrt(2 * (1 - D)).astype(np.float32)
        elif distance == "manhattan":
             D, I = tree.search(X, n_neighbors_extra)
             knn_distances = D.astype(np.float32)
        else:
             D, I = tree.search(X, n_neighbors_extra)
             # D is squared L2 distance. Convert to L2 distance
             knn_distances = np.sqrt(D).astype(np.float32)
        nbrs = I.astype(np.int32)
        
    elif is_mlxvs:
        I, D = tree.search(
            _mlxvs_rows(X, distance),
            n_neighbors_extra,
            itopk_size=max(64, n_neighbors_extra),
        )
        nbrs = np.asarray(I).astype(np.int32)
        knn_distances = _mlxvs_distances(D, distance)

    elif is_voyager or knn_backend == 'voyager':
        I, D = tree.query(X, k=n_neighbors_extra)
        nbrs = I.astype(np.int32)
        # Voyager returns squared distances for Euclidean
        knn_distances = np.sqrt(D).astype(np.float32)

    print_verbose("Found nearest neighbor", verbose)

    pair_neighbors = sample_neighbors_pair_basis(
        n, X, knn_distances, nbrs, n_neighbors)
    return pair_neighbors


def _mlxvs_metric(distance):
    """The mlxvs metric for a PaCMAP distance: angular rows are normalized
    first, so their inner product is the cosine similarity."""
    if distance == "euclidean":
        return "l2"
    if distance == "angular":
        return "inner_product"
    raise NotImplementedError(f"mlxvs backend does not support {distance} metric in this implementation.")


def _mlxvs_rows(X, distance):
    """Rows as mlxvs reads them: float32, unit rows for angular."""
    data = np.ascontiguousarray(X, dtype=np.float32)
    if distance == "angular":
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        data = data / np.maximum(norms, np.finfo(np.float32).tiny)
    return data


def _mlxvs_distances(scores, distance):
    """mlxvs scores (squared euclidean, or cosine similarity) as PaCMAP's
    distances (euclidean, or sqrt(2 (1 - cos)) for angular, as the other
    backends)."""
    scores = np.asarray(scores, dtype=np.float32)
    if distance == "angular":
        return np.sqrt(2 * (1 - np.minimum(scores, 1.0))).astype(np.float32)
    return np.sqrt(np.maximum(scores, 0)).astype(np.float32)


def compute_nearest_neighbors(X, n_neighbors, distance, knn_backend, random_state):
    '''Helper function to compute nearest neighbors.'''
    n, dim = X.shape
    # sample more neighbors than needed because the first one is the point itself
    k = n_neighbors + 1

    tree = None
    nbrs = None
    knn_distances = None

    if knn_backend == 'annoy':
        if AnnoyIndex is None:
            raise ImportError("knn_backend='annoy' requested, but annoy is not installed.")
        tree = AnnoyIndex(dim, metric=distance)
        if random_state is not None:
            tree.set_seed(random_state)
        for i in range(n):
            tree.add_item(i, X[i, :])
        tree.build(20)

        nbrs = np.zeros((n, n_neighbors), dtype=np.int32)
        knn_distances = np.empty((n, n_neighbors), dtype=np.float32)

        for i in range(n):
            nbrs_ = tree.get_nns_by_item(i, k)
            nbrs[i, :] = nbrs_[1:]
            for j in range(n_neighbors):
                knn_distances[i, j] = tree.get_distance(i, nbrs[i, j])
    
    elif knn_backend == 'faiss':
        if faiss is None:
            raise ImportError("faiss is not installed.")
        
        if random_state is not None:
            # logger.warning("Using Faiss with random state: HNSW construction is non-deterministic.")
            faiss.omp_set_num_threads(1)
        # Determine metric
        if distance == 'euclidean':
            index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_L2)
            index.add(X)
            tree = index
            D, I = index.search(X, k)
            nbrs = I[:, 1:].astype(np.int32)
            knn_distances = np.sqrt(D[:, 1:]).astype(np.float32)
            
        elif distance == 'angular':
            index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            X_norm = X.copy()
            faiss.normalize_L2(X_norm)
            index.add(X_norm)
            tree = index
            
            D, I = index.search(X_norm, k)
            nbrs = I[:, 1:].astype(np.int32)
            D = np.minimum(D[:, 1:], 1.0)
            knn_distances = np.sqrt(2 * (1 - D)).astype(np.float32)
            
        elif distance == 'manhattan':
            index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_L1)
            index.add(X)
            tree = index
            
            D, I = index.search(X, k)
            nbrs = I[:, 1:].astype(np.int32)
            knn_distances = D[:, 1:].astype(np.float32)

        else:
            raise NotImplementedError(f"Faiss backend does not support {distance} metric in this implementation.")
        
    elif knn_backend == 'voyager':
        if voyager is None:
            raise ImportError("voyager is not installed.")
        
        if random_state is not None:
            logger.warning("Using Voyager with random state: Determinism depends on the underlying Voyager implementation.")

        if distance == 'euclidean':
            metric = voyager.Space.Euclidean
        elif distance == 'angular':
            metric = voyager.Space.Cosine
        else:
            raise NotImplementedError(f"Voyager backend does not support {distance} metric in this implementation.")
            
        # Voyager accepts random_seed for deterministic behavior
        index = voyager.Index(metric, num_dimensions=dim, random_seed=random_state if random_state is not None else 1)
        index.add_items(X, num_threads=1)
        tree = index
        
        # Query
        I, D = index.query(X, k=k)
        
        # Exclude self
        nbrs = I[:, 1:].astype(np.int32)
        knn_distances = np.sqrt(D[:, 1:]).astype(np.float32)

    elif knn_backend == 'mlxvs':
        if mlxvs is None:
            raise ImportError("knn_backend='mlxvs' requested, but mlxvs is not installed.")
        metric = _mlxvs_metric(distance)
        data = _mlxvs_rows(X, distance)
        # The k-NN graph on the GPU: exact up to 4096 points (so the same on
        # every run), NN-Descent above
        ids, scores = mlxvs.all_neighbors(data, n_neighbors, metric)
        ids = np.asarray(ids)
        nbrs = ids.astype(np.int32)
        knn_distances = _mlxvs_distances(scores, distance)
        # A CAGRA search index for transform(), pruned from the same graph
        graph = mlxvs.cagra_optimize(ids, min(32, n_neighbors))
        tree = mlxvs.CagraIndex(mx.array(data), graph, metric)

    else:
        raise ValueError(f"Unknown knn_backend: {knn_backend}")

    return tree, nbrs, knn_distances


def compute_nearest_neighbors_precomputed(dist_matrix, n_neighbors):
    '''Compute the nearest neighbors directly from a precomputed square
    distance matrix.

    The diagonal is masked out so that a point is never selected as its own
    neighbor, regardless of whether the diagonal is exactly zero.
    '''
    n = dist_matrix.shape[0]
    D = np.array(dist_matrix, dtype=np.float32, copy=True)
    np.fill_diagonal(D, np.inf)
    nbrs = np.argsort(D, axis=1)[:, :n_neighbors].astype(np.int32)
    knn_distances = np.take_along_axis(D, nbrs, axis=1).astype(np.float32)
    # No index tree is built for precomputed distances.
    return None, nbrs, knn_distances


def generate_pair(
        X,
        n_neighbors,
        n_MN,
        n_FP,
        distance='euclidean',
        verbose=True,
        knn_backend='faiss'
):
    '''Generate pairs for the dataset.
    '''
    n, dim = X.shape
    # sample more neighbors than needed
    if n - 1 < n_neighbors:
        logger.warning("Sample size is smaller than number of neighbor pairs"
                       " requested. n_neighbors will be reduced.")
    n_neighbors_extra = min(n_neighbors + 50, n - 1)
    n_neighbors = min(n_neighbors, n - 1)
    if n - 1 < n_FP:
        logger.warning("Sample size is smaller than number of further pairs"
                       " requested. n_FP will be reduced.")
    n_FP = min(n_FP, n - 1)
    if n - 1 < n_MN:
        logger.warning("Sample size is smaller than number of mid-near pairs"
                       " requested. n_MN will be reduced.")
    n_MN = min(n_MN, n - 1)

    if n_neighbors + n_MN + n_FP >= n:
        logger.warning("Sample size is smaller than the total number of assigned points, n_neighbors, n_MN, n_FP would be reorganized")
        
        # Infer ratios from the inputs provided
        if n_neighbors > 0:
            mn_r = n_MN / n_neighbors
            fp_r = n_FP / n_neighbors
            
            n_neighbors = int(n / (1 + mn_r + fp_r))
            n_MN = int(n_neighbors * mn_r)
            n_FP = int(n_neighbors * fp_r)
        else:
            # Edge case handling
            n_neighbors = 0
            n_MN = 0
            n_FP = 0
    
    if distance == 'precomputed':
        tree, nbrs, knn_distances = compute_nearest_neighbors_precomputed(
            X, n_neighbors_extra)
    else:
        tree, nbrs, knn_distances = compute_nearest_neighbors(
            X, n_neighbors_extra, distance, knn_backend, _RANDOM_STATE
        )

    print_verbose("Found nearest neighbor", verbose)
    sig = np.maximum(np.mean(knn_distances[:, 3:6], axis=1), 1e-10)
    print_verbose("Calculated sigma", verbose)
    scaled_dist = scale_dist(knn_distances, sig, nbrs)
    print_verbose("Found scaled dist", verbose)
    pair_neighbors = sample_neighbors_pair(X, scaled_dist, nbrs, n_neighbors)

    if distance == 'precomputed':
        # Mid-near pairs are chosen by looking up entries of the distance
        # matrix directly rather than recomputing distances from features.
        if _RANDOM_STATE is None:
            pair_MN = sample_MN_pair_precomputed(X, n_MN)
        else:
            pair_MN = sample_MN_pair_deterministic_precomputed(
                X, n_MN, _RANDOM_STATE)
    else:
        option = distance_to_option(distance=distance)
        if _RANDOM_STATE is None:
            pair_MN = sample_MN_pair(X, n_MN, option)
        else:
            pair_MN = sample_MN_pair_deterministic(X, n_MN, _RANDOM_STATE, option)

    # Further pairs are sampled uniformly at random and only rely on indices,
    # so the same routine works for both feature and precomputed inputs.
    if _RANDOM_STATE is None:
        pair_FP = sample_FP_pair(X, pair_neighbors, n_neighbors, n_FP)
    else:
        pair_FP = sample_FP_pair_deterministic(
            X, pair_neighbors, n_neighbors, n_FP, _RANDOM_STATE)
    return pair_neighbors, pair_MN, pair_FP, tree


def generate_pair_no_neighbors(
        X,
        n_neighbors,
        n_MN,
        n_FP,
        pair_neighbors,
        distance='euclidean',
        verbose=True
):
    '''Generate mid-near pairs and further pairs for a given dataset.
    This function is useful when the nearest neighbors comes from a given set.
    '''
    if distance == 'precomputed':
        if _RANDOM_STATE is None:
            pair_MN = sample_MN_pair_precomputed(X, n_MN)
        else:
            pair_MN = sample_MN_pair_deterministic_precomputed(
                X, n_MN, _RANDOM_STATE)
    else:
        option = distance_to_option(distance=distance)
        if _RANDOM_STATE is None:
            pair_MN = sample_MN_pair(X, n_MN, option)
        else:
            pair_MN = sample_MN_pair_deterministic(X, n_MN, _RANDOM_STATE, option)

    if _RANDOM_STATE is None:
        pair_FP = sample_FP_pair(X, pair_neighbors, n_neighbors, n_FP)
    else:
        pair_FP = sample_FP_pair_deterministic(
            X, pair_neighbors, n_neighbors, n_FP, _RANDOM_STATE)
    return pair_neighbors, pair_MN, pair_FP


def pacmap(
        X,
        n_dims,
        pair_neighbors,
        pair_MN,
        pair_FP,
        lr,
        num_iters,
        Yinit,
        verbose,
        intermediate,
        inter_snapshots,
        pca_solution,
        tsvd=None
):
    start_time = time.time()
    n, _ = X.shape

    num_iters_total = sum(num_iters)
    if intermediate:
        inter_snapshots = _validate_intermediate_snapshots(inter_snapshots, num_iters_total)
        itr_ind = 0
        intermediate_states = np.empty(
            (len(inter_snapshots), n, n_dims), dtype=np.float32)
    else:
        intermediate_states = None

    # Initialize the embedding
    if isinstance(Yinit, np.ndarray):
        Yinit = Yinit.astype(np.float32)
        scaler = preprocessing.StandardScaler().fit(Yinit)
        Y = scaler.transform(Yinit) * 0.0001
    elif Yinit is None or (isinstance(Yinit, str) and Yinit == "pca"):
        if pca_solution:
            Y = 0.01 * X[:, :n_dims]
        else:
            Y = 0.01 * tsvd.transform(X).astype(np.float32)
    elif (isinstance(Yinit, str) and Yinit == "random"):  # random or hamming distance
        if _RANDOM_STATE is not None:
            np.random.seed(_RANDOM_STATE)
        Y = np.random.normal(size=[n, n_dims]).astype(np.float32) * 0.0001
    else:
        raise ValueError((f"The argument init is of the type {type(Yinit)}. "
                          "Currently, PaCMAP only supports user supplied "
                          "numpy.ndarray object as input, or one of "
                          "['pca', 'random']."))

    # Initialize parameters for optimizer
    w_MN_init = 1000.
    beta1 = 0.9
    beta2 = 0.999
    m = np.zeros_like(Y, dtype=np.float32)
    v = np.zeros_like(Y, dtype=np.float32)

    if intermediate and inter_snapshots[0] == 0:
        itr_ind = 1  # move counter to one step
        intermediate_states[0, :, :] = Y

    print_verbose(
        (pair_neighbors.shape, pair_MN.shape, pair_FP.shape), verbose)

    for itr in range(num_iters_total):
        w_MN, w_neighbors, w_FP = find_weight(w_MN_init, itr, num_iters=num_iters)

        grad = pacmap_grad(Y, pair_neighbors, pair_MN,
                           pair_FP, w_neighbors, w_MN, w_FP)
        C = grad[-1, 0]
        if verbose and itr == 0:
            print(f"Initial Loss: {C}")
        update_embedding_adam(Y, grad, m, v, beta1, beta2, lr, itr)

        if intermediate and itr_ind < len(inter_snapshots):
            if (itr + 1) == inter_snapshots[itr_ind]:
                intermediate_states[itr_ind, :, :] = Y
                itr_ind += 1
        if (itr + 1) % 10 == 0:
            print_verbose("Iteration: %4d, Loss: %f" % (itr + 1, C), verbose)

    elapsed = time.time() - start_time
    print_verbose(f"Elapsed time: {elapsed:.2f}s", verbose)

    return Y, intermediate_states, pair_neighbors, pair_MN, pair_FP


def pacmap_fit(
        X,
        embedding,
        n_dims,
        pair_XP,
        lr,
        num_iters,
        Yinit,
        verbose,
        intermediate,
        inter_snapshots,
        pca_solution=False,
        tsvd=None
):
    '''PaCMAP optimization for new data.
    '''
    start_time = time.time()
    n, high_dim = X.shape

    num_iters_total = sum(num_iters)
    if intermediate:
        inter_snapshots = _validate_intermediate_snapshots(inter_snapshots, num_iters_total)
        itr_ind = 0
        intermediate_states = np.empty(
            (len(inter_snapshots), n, n_dims), dtype=np.float32)
    else:
        intermediate_states = None

    # Initialize the embedding
    if isinstance(Yinit, np.ndarray):
        Yinit = Yinit.astype(np.float32)
        scaler = preprocessing.StandardScaler().fit(Yinit)
        Y = np.concatenate([embedding, scaler.transform(Yinit) * 0.0001])
    elif Yinit is None or (isinstance(Yinit, str) and Yinit == "pca"):
        if pca_solution:
            Y = np.concatenate([embedding, 0.01 * X[:, :n_dims]])
        else:
            Y = np.concatenate(
                [embedding, 0.01 * tsvd.transform(X).astype(np.float32)])
    elif (isinstance(Yinit, str) and Yinit == "random"):  # random or hamming distance
        if _RANDOM_STATE is not None:
            np.random.seed(_RANDOM_STATE)
        Y = np.concatenate(
            [embedding, 0.0001 * np.random.normal(size=[X.shape[0], n_dims]).astype(np.float32)])
    else:
        raise ValueError((f"The argument init is of the type {type(Yinit)}. "
                          "Currently, PaCMAP only supports user supplied "
                          "numpy.ndarray object as input, or one of "
                          "['pca', 'random']."))

    beta1 = 0.9
    beta2 = 0.999
    m = np.zeros_like(Y, dtype=np.float32)
    v = np.zeros_like(Y, dtype=np.float32)

    if intermediate and inter_snapshots[0] == 0:
        itr_ind = 1  # move counter to one step
        intermediate_states[0, :, :] = Y[embedding.shape[0]:]

    print_verbose(pair_XP.shape, verbose)

    for itr in range(num_iters_total):
        _, w_neighbors, _ = find_weight(0, itr, num_iters=num_iters)

        grad = pacmap_grad_fit(Y, pair_XP, w_neighbors)
        C = grad[-1, 0]
        if verbose and itr == 0:
            print(f"Initial Loss: {C}")
        update_embedding_adam(Y, grad, m, v, beta1, beta2, lr, itr)

        if intermediate and itr_ind < len(inter_snapshots):
            if (itr+1) == inter_snapshots[itr_ind]:
                intermediate_states[itr_ind, :, :] = Y[embedding.shape[0]:]
                itr_ind += 1
        if (itr + 1) % 10 == 0:
            print_verbose("Iteration: %4d, Loss: %f" % (itr + 1, C), verbose)

    elapsed = str(datetime.timedelta(seconds=time.time() - start_time))
    print_verbose("Elapsed time: %s" % (elapsed), verbose)
    return Y, intermediate_states


def save(instance, common_prefix: str):
    '''
    Save PaCMAP instance to a location specified by the user.

    PaCMAP uses ANNOY, Faiss, or Voyager for graph construction, which cannot always be pickled directly. 
    We provide this function as an alternative to save a PaCMAP instance by storing the 
    index instance and other parts of PaCMAP separately.
    '''
    extra_info = ""
    temp_tree = instance.tree
    
    # Precomputed distances have no index (tree is None), so there is nothing to save.
    if instance.save_tree and instance.tree is not None:
        # Check backend type based on the tree object type safely
        is_annoy = AnnoyIndex is not None and isinstance(instance.tree, AnnoyIndex)
        is_faiss = faiss is not None and isinstance(instance.tree, faiss.Index)
        is_voyager = voyager is not None and isinstance(instance.tree, voyager.Index)
        is_mlxvs = mlxvs is not None and isinstance(instance.tree, mlxvs.CagraIndex)

        if is_annoy:
            instance.tree.save(f"{common_prefix}.ann")
            extra_info = f", and the Annoy Index is saved at {common_prefix}.ann"
        elif is_faiss:
            faiss.write_index(instance.tree, f"{common_prefix}.faiss")
            extra_info = f", and the Faiss Index is saved at {common_prefix}.faiss"
        elif is_voyager:
            instance.tree.save(f"{common_prefix}.voyager")
            extra_info = f", and the Voyager Index is saved at {common_prefix}.voyager"
        elif is_mlxvs:
            instance.tree.save(f"{common_prefix}.safetensors")
            extra_info = f", and the mlxvs Index is saved at {common_prefix}.safetensors"
        
        instance.tree = None  # Remove the tree for pickle

    # Save the other parts
    with open(f"{common_prefix}.pkl", "wb") as fp:
        pkl.dump(instance, fp)

    print(f"The PaCMAP instance is successfully saved at {common_prefix}.pkl{extra_info}.")
    print(f"To load the instance again, please do `pacmap.load({common_prefix})`.")

    if instance.save_tree and temp_tree is not None:
        # Reload the Index
        instance.tree = temp_tree  # reload the index
        assert instance.tree is not None


def attach_index(reducer, index_path: str):
    # Determine which backend to load based on reducer configuration
    # If not explicitly stored, we might guess from file extension or default to Annoy
    # Here we assume the reducer stores its backend choice or we infer from extension if possible
    
    backend = getattr(reducer, 'knn_backend', 'faiss') # Default to faiss for backward compatibility
    
    if backend == 'annoy':
        if AnnoyIndex is None:
            raise ImportError("Cannot load Annoy index: annoy module not found.")
        reducer.tree = AnnoyIndex(reducer.num_dimensions, reducer.distance)
        reducer.tree.load(index_path)  # mmap the file
    elif backend == 'faiss':
        if faiss is None: raise ImportError("Cannot load Faiss index: faiss module not found.")
        reducer.tree = faiss.read_index(index_path)
    elif backend == 'voyager':
        if voyager is None: raise ImportError("Cannot load Voyager index: voyager module not found.")
        if os.name == "nt":
            # Voyager's native path reader can fail on valid Windows index files.
            with open(index_path, "rb") as fp:
                reducer.tree = voyager.Index.load(fp)
        else:
            reducer.tree = voyager.Index.load(index_path)
    elif backend == 'mlxvs':
        if mlxvs is None: raise ImportError("Cannot load mlxvs index: mlxvs module not found.")
        reducer.tree = mlxvs.CagraIndex.load(index_path)
    else:
        raise ValueError(f"Unknown knn_backend: {backend}")
        
    return reducer


def load(
        common_prefix: Optional[str] = None,
        reducer_path: Optional[str] = None,
        index_path: Optional[str] = None,
    ):
    '''
    Load PaCMAP instance from a location specified by the user.
    If the index and reducer are saved with `common_prefix`,
    this will load both into the returned object.

    Otherwise, pass `index_path` to attach any saved index and
    `reducer_path` to load the saved associated reducer object.

    Note: only one of `common_prefix` or `reducer_path` is needed.
    '''
    if reducer_path is not None:
        with open(reducer_path, "rb") as fp:
            instance = pkl.load(fp)
    else:
        with open(f"{common_prefix}.pkl", "rb") as fp:
            instance = pkl.load(fp)

    # Determine backend for extension checking
    backend = getattr(instance, 'knn_backend', 'faiss')
    
    ext_map = {
        'annoy': '.ann',
        'faiss': '.faiss',
        'voyager': '.voyager',
        'mlxvs': '.safetensors',
    }
    default_ext = ext_map.get(backend, '.ann')

    if index_path is not None:
        instance = attach_index(instance, index_path)
    else:  # attempt to load index from common path
        index_path = f"{common_prefix}{default_ext}"
        if os.path.exists(index_path):
            instance = attach_index(instance, index_path)

    return instance


class PaCMAP(BaseEstimator):
    '''Pairwise Controlled Manifold Approximation.

    Maps high-dimensional dataset to a low-dimensional embedding.
    This class inherits the sklearn BaseEstimator, and we tried our best to
    follow the sklearn api. For details of this method, please refer to our publication:
    https://www.jmlr.org/papers/volume22/20-1061/20-1061.pdf

    Parameters
    ---------
    n_components: int, default=2
        Dimensions of the embedded space. We recommend to use 2 or 3.

    n_neighbors: int, default=10
        Number of neighbors considered for nearest neighbor pairs for local structure preservation.

    MN_ratio: float, default=0.5
        Ratio of mid near pairs to nearest neighbor pairs (e.g. n_neighbors=10, MN_ratio=0.5 --> 5 Mid near pairs)
        Mid near pairs are used for global structure preservation.

    FP_ratio: float, default=2.0
        Ratio of further pairs to nearest neighbor pairs (e.g. n_neighbors=10, FP_ratio=2 --> 20 Further pairs)
        Further pairs are used for both local and global structure preservation.

    pair_neighbors: numpy.ndarray, optional
        Nearest neighbor pairs constructed from a previous run or from outside functions.

    pair_MN: numpy.ndarray, optional
        Mid near pairs constructed from a previous run or from outside functions.

    pair_FP: numpy.ndarray, optional
        Further pairs constructed from a previous run or from outside functions.

    distance: string, default="euclidean"
        Distance metric used for high-dimensional space. Allowed metrics include euclidean, manhattan, angular, hamming.
        Set to "precomputed" to pass a user-provided square (n_samples, n_samples) distance matrix as ``X`` to
        ``fit`` / ``fit_transform`` instead of a feature matrix. When "precomputed" is used, ``apply_pca`` is ignored,
        the default initialization becomes 'random' (init='pca' is not available), and ``transform`` is not supported.

    lr: float, default=1.0
        Learning rate of the Adam optimizer for embedding.

    num_iters: tuple[int, int, int] or int, default=(100, 100, 250)
        Tuple with number of iterations for the optimization of embedding for each stage.
        If a single integer is provided, this parameter will be set to (100, 100, num_iters), following the original
        implementation.

    verbose: bool, default=False
        Whether to print additional information during initialization and fitting.

    apply_pca: bool, default=True
        Whether to apply PCA on the data before pair construction. Ignored when ``distance="precomputed"``.

    intermediate: bool, default=False
        Whether to return intermediate state of the embedding during optimization.
        If True, returns a series of embedding during different stages of optimization.

    intermediate_snapshots: list[int], optional
        The index of step where an intermediate snapshot of the embedding is taken.
        If intermediate sets to True, the default value will be [0, 10, 30, 60, 100, 120, 140, 170, 200, 250, 300, 350, 450]
        Steps must be nonempty, strictly increasing integers between 0 and the
        total number of iterations. For shorter runs, provide steps in that range.

    random_state: int, optional
        Random state for the pacmap instance.
        Setting random state is useful for repeatability.

    save_tree: bool, default=False
        Whether to save the annoy index tree after finding the nearest neighbor pairs.
        Default to False for memory saving. Setting this option to True can make `transform()` method faster.

    knn_backend: str, default="faiss"
        The backend library to use for Nearest Neighbor search. Options: 'annoy', 'faiss', 'voyager', 'mlxvs'.
        'faiss' is the default and generally faster. 'annoy' and 'voyager' are also available.
        'mlxvs' runs on the GPU of Apple silicon Macs (``pip install mlxvs``) and supports the
        'euclidean' and 'angular' distances.
        Ignored when ``distance="precomputed"``.

    numba_threads: int or None, default=None
        Number of Numba workers used during fitting, pair sampling and transform.
        None preserves the calling thread's current Numba setting. A positive
        integer must not exceed the pool configured by NUMBA_NUM_THREADS.
        The previous setting is restored after each call, including on errors.
        This does not control nearest-neighbor backends or BLAS/PCA workers.
    '''

    def __init__(self,
                 n_components=2,
                 n_neighbors=10,
                 MN_ratio=0.5,
                 FP_ratio=2.0,
                 pair_neighbors=None,
                 pair_MN=None,
                 pair_FP=None,
                 distance="euclidean",
                 lr=1.0,
                 num_iters=(100, 100, 250),
                 verbose=False,
                 apply_pca=True,
                 intermediate=False,
                 intermediate_snapshots=[
                     0, 10, 30, 60, 100, 120, 140, 170, 200, 250, 300, 350, 450],
                 random_state=None,
                 save_tree=False,
                 knn_backend="faiss",
                 numba_threads=None
                 ):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.MN_ratio = MN_ratio
        self.FP_ratio = FP_ratio
        self.pair_neighbors = pair_neighbors
        self.pair_MN = pair_MN
        self.pair_FP = pair_FP
        self.distance = distance
        self.lr = lr
        self.num_iters = num_iters if hasattr(num_iters, "__len__") else (100, 100, num_iters)
        self.apply_pca = apply_pca
        self.verbose = verbose
        self.intermediate = intermediate
        self.save_tree = save_tree
        self.intermediate_snapshots = intermediate_snapshots
        self.knn_backend = knn_backend
        self.numba_threads = numba_threads

        global _RANDOM_STATE
        if random_state is not None:
            assert (isinstance(random_state, int))
            self.random_state = random_state
            _RANDOM_STATE = random_state  # Set random state for numba functions
            logger.warning(f'Warning: random state is set to {_RANDOM_STATE}.')
        else:
            try:
                if _RANDOM_STATE is not None:
                    logger.warning('Warning: random state is removed.')
            except NameError:
                pass
            self.random_state = 0
            _RANDOM_STATE = None  # Reset random state

        # Raise error on initialization with an incorrect distance metric.
        VALID_METRICS = {"angular", "euclidean", "manhattan", "hamming", "dot", "precomputed"}
        if self.distance not in VALID_METRICS:
            raise NotImplementedError(
                "`distance` must be one of {}".format(", ".join(VALID_METRICS))
            )

        if self.n_components < 1:
            raise ValueError(
                "The number of projection dimensions must be at least 1."
            )
        if self.n_components != 2:
            logger.warning("Note: `n_components != 2` have not been thoroughly tested.")
        if self.lr <= 0:
            raise ValueError("The learning rate must be larger than 0.")
        if self.distance == "hamming" and apply_pca:
            logger.warning(
                "apply_pca = True for Hamming distance. This option will be ignored.")
        if not self.apply_pca and self.distance != "precomputed":
            logger.warning(
                "Running NN Backend on high-dimensional data. Nearest-neighbor search may be slow!")
        
        # Backend availability check
        if self.knn_backend == "faiss" and faiss is None:
            raise ImportError("knn_backend='faiss' requested, but faiss is not installed.")
        if self.knn_backend == "voyager" and voyager is None:
            raise ImportError("knn_backend='voyager' requested, but voyager is not installed.")
        if self.knn_backend == "mlxvs" and mlxvs is None:
            raise ImportError("knn_backend='mlxvs' requested, but mlxvs is not installed "
                              "(macOS on Apple silicon only: `pip install mlxvs`).")

    def decide_num_pairs(self, n):
        if self.n_neighbors is None:
            if n <= 10000:
                self.n_neighbors = 10
            else:
                self.n_neighbors = int(round(10 + 15 * (np.log10(n) - 4)))
        self.n_MN = int(round(self.n_neighbors * self.MN_ratio))
        self.n_FP = int(round(self.n_neighbors * self.FP_ratio))

        if n - 1 < self.n_neighbors:
            logger.warning("Sample size is smaller than number of neighbor pairs"
                           " requested. n_neighbors will be reduced.")
        self.n_neighbors = min(self.n_neighbors, n - 1)
        if n - 1 < self.n_FP:
            logger.warning("Sample size cannot accommodate number of further pairs"
                           " requested. n_FP will be reduced.")
        self.n_FP = min(self.n_FP, n - 1 - self.n_neighbors)
        if n - 1 < self.n_MN:
            logger.warning("Sample size is smaller than number of mid-near pairs"
                           " requested. n_MN will be reduced.")
        self.n_MN = min(self.n_MN, n - 1)


        if self.n_neighbors + self.n_MN + self.n_FP >= n:
            logger.warning("Sample size is smaller than the total number of assigned points, n_neighbors, n_MN, n_FP would be reorganized")
            self.n_neighbors = int(n / ( 1 + self.MN_ratio + self.FP_ratio))
            self.n_MN = int(n / ( 1 + self.MN_ratio + self.FP_ratio) * self.MN_ratio)
            self.n_FP = int(n / ( 1 + self.MN_ratio + self.FP_ratio) * self.FP_ratio)


        disable_checks = os.environ.get("PACMAP_DISABLE_CHECKS", "").lower() in {"1", "true", "yes"}
        if self.n_neighbors < 1:
            msg = "The number of nearest neighbors can't be less than 1"
            if disable_checks:
                logger.warning(msg)
            else:
                raise ValueError(msg)
        if self.n_FP < 1:
            msg = "The number of further points can't be less than 1"
            if disable_checks:
                logger.warning(msg)
            else:
                raise ValueError(msg)

    def _check_precomputed(self, X, init):
        '''Validate the input and resolve the initialization when
        ``distance="precomputed"``.

        The input must be a square (n_samples, n_samples) distance matrix.
        Since a feature representation is unavailable, PCA initialization is not
        possible: an explicit ``init='pca'`` is rejected, and the default
        (``init is None``) falls back to random initialization.
        '''
        if self.distance != "precomputed":
            return init
        if X.ndim != 2 or X.shape[0] != X.shape[1]:
            raise ValueError(
                "When distance='precomputed', X must be a square "
                "(n_samples, n_samples) distance matrix, but got shape "
                f"{X.shape}.")
        if init is None:
            init = "random"
        elif isinstance(init, str) and init == "pca":
            raise ValueError(
                "init='pca' is not supported when distance='precomputed', "
                "because no feature representation is available. Please use "
                "init='random' or provide a numpy.ndarray for init.")
        return init

    @_limit_numba_threads
    def fit(self, X, init=None, save_pairs=True):
        '''Projects a high dimensional dataset into a low-dimensional embedding, without returning the output.

        Parameters
        ---------
        X: numpy.ndarray
            The high-dimensional dataset that is being projected.
            An embedding will get created based on parameters of the PaCMAP instance.
            When ``distance="precomputed"``, ``X`` must instead be a square
            (n_samples, n_samples) matrix of pairwise distances.

        init: str, optional
            One of ['pca', 'random']. Initialization of the embedding, default='pca'.
            If 'pca', then the low dimensional embedding is initialized to the PCA mapped dataset.
            If 'random', then the low dimensional embedding is initialized with a Gaussian distribution.
            When ``distance="precomputed"``, 'pca' is unavailable and the default is 'random'.

        save_pairs: bool, optional
            Whether to save the pairs that are sampled from the dataset. Useful for reproducing results.
        '''

        X = np.copy(X).astype(np.float32)
        init = self._check_precomputed(X, init)
        # Preprocess the dataset
        n, dim = X.shape
        if n <= 1:
            raise ValueError("The sample size must be larger than 1.")
        X, pca_solution, tsvd, self.xmin, self.xmax, self.xmean = preprocess_X(
            X, self.distance, self.apply_pca, self.verbose, self.random_state, dim, self.n_components)
        self.tsvd_transformer = tsvd
        self.pca_solution = pca_solution
        # Deciding the number of pairs
        self.decide_num_pairs(n)
        print_verbose(
            "PaCMAP(n_neighbors={}, n_MN={}, n_FP={}, distance={}, "
            "lr={}, n_iters={}, apply_pca={}, opt_method='adam', "
            "verbose={}, intermediate={}, seed={}, knn_backend={})".format(
                self.n_neighbors,
                self.n_MN,
                self.n_FP,
                self.distance,
                self.lr,
                self.num_iters,
                self.apply_pca,
                self.verbose,
                self.intermediate,
                _RANDOM_STATE,
                self.knn_backend
            ), self.verbose
        )
        # Sample pairs
        self.sample_pairs(X, self.save_tree)
        self.num_instances = X.shape[0]
        self.num_dimensions = X.shape[1]
        # Initialize and Optimize the embedding
        self.embedding_, self.intermediate_states, self.pair_neighbors, self.pair_MN, self.pair_FP = pacmap(
            X,
            self.n_components,
            self.pair_neighbors,
            self.pair_MN,
            self.pair_FP,
            self.lr,
            self.num_iters,
            init,
            self.verbose,
            self.intermediate,
            self.intermediate_snapshots,
            pca_solution,
            self.tsvd_transformer
        )
        if not save_pairs:
            self.del_pairs()
        return self

    def fit_transform(self, X, init=None, save_pairs=True):
        '''Projects a high dimensional dataset into a low-dimensional embedding and return the embedding.

        Parameters
        ---------
        X: numpy.ndarray
            The high-dimensional dataset that is being projected.
            An embedding will get created based on parameters of the PaCMAP instance.

        init: str, optional
            One of ['pca', 'random']. Initialization of the embedding, default='pca'.
            If 'pca', then the low dimensional embedding is initialized to the PCA mapped dataset.
            If 'random', then the low dimensional embedding is initialized with a Gaussian distribution.

        save_pairs: bool, optional
            Whether to save the pairs that are sampled from the dataset. Useful for reproducing results.
        '''

        self.fit(X, init, save_pairs)
        if self.intermediate:
            return self.intermediate_states
        else:
            return self.embedding_

    @_limit_numba_threads
    def transform(self, X, basis=None, init=None, save_pairs=True):
        '''Projects a high dimensional dataset into existing embedding space and return the embedding.
        Warning: In the current version of implementation, the `transform` method will treat the input as an
        additional dataset, which means the same point could be mapped into a different place.

        Parameters
        ---------
        X: numpy.ndarray
            The new high-dimensional dataset that is being projected.
            An embedding will get created based on parameters of the PaCMAP instance.

        basis: numpy.ndarray
            The original dataset that have already been applied during the `fit` or `fit_transform` process.
            If `save_tree == False`, then the basis is required to reconstruct the ANNOY tree instance.
            If `save_tree == True`, then it's unnecessary to provide the original dataset again.

        init: str, optional
            One of ['pca', 'random']. Initialization of the embedding, default='pca'.
            If 'pca', then the low dimensional embedding is initialized to the PCA mapped dataset.
            The PCA instance will be the same one that was applied to the original dataset during
            the `fit` or `fit_transform` process. If 'random', then the low dimensional embedding
            is initialized with a Multivariate Gaussian distribution.

        save_pairs: bool, optional
            Whether to save the pairs that are sampled from the dataset. Useful for reproducing results.
        '''

        # If the estimator is not fitted, then raise NotFittedError
        check_is_fitted(estimator=self, attributes="embedding_")

        if self.distance == "precomputed":
            raise NotImplementedError(
                "transform() is not supported when distance='precomputed'. "
                "Fitting with a precomputed distance matrix does not retain a "
                "feature representation or index that could be queried for new "
                "points. Please recompute the embedding with fit/fit_transform "
                "on the combined distance matrix instead.")

        # Preprocess the data
        X = np.copy(X).astype(np.float32)
        X = preprocess_X_new(X, self.distance, self.xmin, self.xmax,
                             self.xmean, self.tsvd_transformer,
                             self.apply_pca, self.verbose)
        if basis is not None and self.tree is None:
            basis = np.copy(basis).astype(np.float32)
            basis = preprocess_X_new(basis, self.distance, self.xmin, self.xmax,
                                     self.xmean, self.tsvd_transformer,
                                     self.apply_pca, self.verbose)
        # Sample pairs
        self.pair_XP = generate_extra_pair_basis(basis, X,
                                                 self.n_neighbors,
                                                 self.tree,
                                                 self.distance,
                                                 self.verbose,
                                                 self.knn_backend
                                                 )
        # Initialize and Optimize the embedding
        Y, intermediate_states = pacmap_fit(X, self.embedding_, self.n_components, self.pair_XP, self.lr,
                                            self.num_iters, init, self.verbose,
                                            self.intermediate, self.intermediate_snapshots,
                                            self.pca_solution, self.tsvd_transformer)

        if not save_pairs:
            self.pair_XP = None

        if self.intermediate:
            return intermediate_states
        else:
            return Y[self.embedding_.shape[0]:, :]

    @_limit_numba_threads
    def sample_pairs(self, X, save_tree):
        '''
        Sample PaCMAP pairs from the dataset.

        Parameters
        ---------
        X: numpy.ndarray
            The high-dimensional dataset that is being projected.

        save_tree: bool
            Whether to save the annoy index tree after finding the nearest neighbor pairs.
        '''
        # Creating pairs
        print_verbose("Finding pairs", self.verbose)
        if self.pair_neighbors is None:
            self.pair_neighbors, self.pair_MN, self.pair_FP, self.tree = generate_pair(
                X, self.n_neighbors, self.n_MN, self.n_FP, self.distance, self.verbose, self.knn_backend
            )
            print_verbose("Pairs sampled successfully.", self.verbose)
        elif self.pair_MN is None and self.pair_FP is None:
            print_verbose(
                "Using user provided nearest neighbor pairs.", self.verbose)
            assert self.pair_neighbors.shape == (
                X.shape[0] * self.n_neighbors, 2), "The shape of the user provided nearest neighbor pairs is incorrect."
            self.pair_neighbors, self.pair_MN, self.pair_FP = generate_pair_no_neighbors(
                X, self.n_neighbors, self.n_MN, self.n_FP, self.pair_neighbors, self.distance, self.verbose
            )
            print_verbose("Pairs sampled successfully.", self.verbose)
        else:
            print_verbose("Using stored pairs.", self.verbose)

        if not save_tree:
            self.tree = None

        return self

    def del_pairs(self):
        '''
        Delete stored pairs.
        '''
        self.pair_neighbors = None
        self.pair_MN = None
        self.pair_FP = None
        return self

@numba.njit("i4[:](i4,i4,i4[:],i4, f4[:,:], f4)", nogil=True, cache=True)
def sample_FP_nearby(n_samples, maximum, reject_ind, self_ind, Y, low_dist_thres):
    """Resample `n_samples` samples from `maximum` points, excluding the `reject_ind` points, 
    and the low-dimension distance that is more than the `low_dist_thres`."""
    result = np.empty(n_samples, dtype=np.int32)
    for i in range(n_samples):
        reject_sample = True
        count = 0
        while reject_sample:
            j = np.random.randint(maximum)
            count += 1
            if j == self_ind:
                continue
            for k in range(i):
                if j == result[k]:
                    break
            else:
                for k in range(reject_ind.shape[0]):
                    if j == reject_ind[k]:
                        break
                else:
                    if euclid_dist(Y[self_ind], Y[j]) > low_dist_thres:
                        continue
                    else:
                        reject_sample = False
            
            if count > 100:
                j = -1
                reject_sample = False
        result[i] = j
    return result

@numba.njit("i4[:,:](f4[:,:],i4[:,:],i4[:,:], f4[:,:], f4)", parallel=True, nogil=True, cache=True)
def sample_FP_pair_nearby(X, pair_neighbors, old_pair_FP, Y, low_dist_thres):
    '''Resample Further pairs for local graph adjustment'''
    n = X.shape[0]

    n_neighbors = pair_neighbors.shape[0]//n
    n_FP = old_pair_FP.shape[0]//n

    pair_FP = np.empty((n * n_FP, 2), dtype=np.int32)
    for i in numba.prange(n):
        FP_index = sample_FP_nearby(
            n_samples=n_FP,
            maximum=n,
            reject_ind=pair_neighbors[i * n_neighbors:(i + 1) * n_neighbors, 1],
            self_ind=i,
            Y=Y,
            low_dist_thres=low_dist_thres
        )
        for k in numba.prange(n_FP):
            pair_FP[i*n_FP + k][0] = i
            if FP_index[k] == -1:
                pair_FP[i*n_FP + k][1] = old_pair_FP[i*n_FP + k][1]
            else:
                pair_FP[i*n_FP + k][1] = FP_index[k]
    return pair_FP

@numba.njit("f4[:,:](f4[:,:],i4[:,:],i4[:,:],i4[:,:],f4,f4,f4,f4)", parallel=True, nogil=True, cache=True)
def pacmap_grad_nearby_recip_sqrt(Y, pair_neighbors, pair_MN, pair_FP, w_neighbors, w_MN, w_FP, NN_coef_recip):
    '''Calculate the gradient for localmap embedding given the particular set of weights.'''
    n, dim = Y.shape
    grad = np.zeros((n+1, dim), dtype=np.float32)
    y_ij = np.empty(dim, dtype=np.float32)
    loss = np.zeros(4, dtype=np.float32)
    # NN
    for t in range(pair_neighbors.shape[0]):
        i = pair_neighbors[t, 0]
        j = pair_neighbors[t, 1]
        d_ij = 1.0
        for d in range(dim):
            y_ij[d] = Y[i, d] - Y[j, d]
            d_ij += y_ij[d] ** 2
        loss[0] += w_neighbors * (d_ij/(10. + d_ij))
        w1 = w_neighbors * (20./(10. + d_ij) ** 2)
        w1 *= NN_coef_recip/(np.sqrt(d_ij))
        for d in range(dim):
            grad[i, d] += w1 * y_ij[d]
            grad[j, d] -= w1 * y_ij[d]
    # MN
    for tt in range(pair_MN.shape[0]):
        i = pair_MN[tt, 0]
        j = pair_MN[tt, 1]
        d_ij = 1.0
        for d in range(dim):
            y_ij[d] = Y[i][d] - Y[j][d]
            d_ij += y_ij[d] ** 2
        loss[1] += w_MN * d_ij/(10000. + d_ij)
        w = w_MN * 20000./(10000. + d_ij) ** 2
        for d in range(dim):
            grad[i, d] += w * y_ij[d]
            grad[j, d] -= w * y_ij[d]
    # FP
    for ttt in range(pair_FP.shape[0]):
        i = pair_FP[ttt, 0]
        j = pair_FP[ttt, 1]
        d_ij = 1.0
        for d in range(dim):
            y_ij[d] = Y[i, d] - Y[j, d]
            d_ij += y_ij[d] ** 2
        loss[2] += w_FP * 1./(1. + d_ij)
        w1 = w_FP * 2./(1. + d_ij) ** 2
        for d in range(dim):
            grad[i, d] -= w1 * y_ij[d]
            grad[j, d] += w1 * y_ij[d]
    grad[-1, 0] = loss.sum()
    return grad

def localmap(
        X,
        n_dims,
        pair_neighbors,
        pair_MN,
        pair_FP,
        lr,
        num_iters,
        Yinit,
        verbose,
        intermediate,
        inter_snapshots,
        pca_solution,
        low_dist_thres,
        tsvd=None
):
    start_time = time.time()
    n, _ = X.shape

    num_iters_total = sum(num_iters)
    if intermediate:
        inter_snapshots = _validate_intermediate_snapshots(inter_snapshots, num_iters_total)
        itr_ind = 0
        intermediate_states = np.empty(
            (len(inter_snapshots), n, n_dims), dtype=np.float32)
    else:
        intermediate_states = None

    # Initialize the embedding
    if isinstance(Yinit, np.ndarray):
        Yinit = Yinit.astype(np.float32)
        scaler = preprocessing.StandardScaler().fit(Yinit)
        Y = scaler.transform(Yinit) * 0.0001
    elif Yinit is None or (isinstance(Yinit, str) and Yinit == "pca"):
        if pca_solution:
            Y = 0.01 * X[:, :n_dims]
        else:
            Y = 0.01 * tsvd.transform(X).astype(np.float32)
    elif (isinstance(Yinit, str) and Yinit == "random"):  # random or hamming distance
        if _RANDOM_STATE is not None:
            np.random.seed(_RANDOM_STATE)
        Y = np.random.normal(size=[n, n_dims]).astype(np.float32) * 0.0001
    else:
        raise ValueError((f"The argument init is of the type {type(Yinit)}. "
                          "Currently, PaCMAP only supports user supplied "
                          "numpy.ndarray object as input, or one of "
                          "['pca', 'random']."))

    # Initialize parameters for optimizer
    w_MN_init = 1000.
    beta1 = 0.9
    beta2 = 0.999
    m = np.zeros_like(Y, dtype=np.float32)
    v = np.zeros_like(Y, dtype=np.float32)

    if intermediate and inter_snapshots[0] == 0:
        itr_ind = 1  # move counter to one step
        intermediate_states[0, :, :] = Y

    print_verbose(
        (pair_neighbors.shape, pair_MN.shape, pair_FP.shape), verbose)

    for itr in range(num_iters_total):
        w_MN, w_neighbors, w_FP = find_weight(w_MN_init, itr, num_iters=num_iters)

        if itr > num_iters[0] + num_iters[1]:
            grad = pacmap_grad_nearby_recip_sqrt(Y, pair_neighbors, pair_MN,
                                                    pair_FP, w_neighbors, w_MN, w_FP, low_dist_thres/2)
        else:
            grad = pacmap_grad(Y, pair_neighbors, pair_MN,
                            pair_FP, w_neighbors, w_MN, w_FP)
        C = grad[-1, 0]
        if verbose and itr == 0:
            print(f"Initial Loss: {C}")
        update_embedding_adam(Y, grad, m, v, beta1, beta2, lr, itr)

        if (itr > num_iters[0] + num_iters[1]) and (itr % 10 == 0):
            pair_FP = sample_FP_pair_nearby(X, pair_neighbors, pair_FP, Y, low_dist_thres)

        if intermediate and itr_ind < len(inter_snapshots):
            if (itr + 1) == inter_snapshots[itr_ind]:
                intermediate_states[itr_ind, :, :] = Y
                itr_ind += 1
        if (itr + 1) % 10 == 0:
            print_verbose("Iteration: %4d, Loss: %f" % (itr + 1, C), verbose)

    elapsed = time.time() - start_time
    print_verbose(f"Elapsed time: {elapsed:.2f}s", verbose)

    return Y, intermediate_states, pair_neighbors, pair_MN, pair_FP


class LocalMAP(PaCMAP):
    '''LocalMAP: Local Graph Adjustment Manifold Approximation and Projection.

    Maps high-dimensional dataset to a low-dimensional embedding with additional local graph adjustment.
    This class inherits the original PaCMAP Clas, and  it supports the the sklearn api. 
    For details of this method, please refer to our publication:
    https://doi.org/10.1609/aaai.v39i20.35436

    Parameters
    ---------
    n_components: int, default=2
        Dimensions of the embedded space. We recommend to use 2 or 3.

    n_neighbors: int, default=10
        Number of neighbors considered for nearest neighbor pairs for local structure preservation.

    MN_ratio: float, default=0.5
        Ratio of mid near pairs to nearest neighbor pairs (e.g. n_neighbors=10, MN_ratio=0.5 --> 5 Mid near pairs)
        Mid near pairs are used for global structure preservation.

    FP_ratio: float, default=2.0
        Ratio of further pairs to nearest neighbor pairs (e.g. n_neighbors=10, FP_ratio=2 --> 20 Further pairs)
        Further pairs are used for both local and global structure preservation.

    pair_neighbors: numpy.ndarray, optional
        Nearest neighbor pairs constructed from a previous run or from outside functions.

    pair_MN: numpy.ndarray, optional
        Mid near pairs constructed from a previous run or from outside functions.

    pair_FP: numpy.ndarray, optional
        Further pairs constructed from a previous run or from outside functions.

    distance: string, default="euclidean"
        Distance metric used for high-dimensional space. Allowed metrics include euclidean, manhattan, angular, hamming.
        Set to "precomputed" to pass a user-provided square (n_samples, n_samples) distance matrix as ``X`` to
        ``fit`` / ``fit_transform`` instead of a feature matrix. When "precomputed" is used, ``apply_pca`` is ignored,
        the default initialization becomes 'random' (init='pca' is not available), and ``transform`` is not supported.

    lr: float, default=1.0
        Learning rate of the Adam optimizer for embedding.

    num_iters: tuple[int, int, int] or int, default=(100, 100, 250)
        Tuple with number of iterations for the optimization of embedding for each stage.
        If a single integer is provided, this parameter will be set to (100, 100, num_iters), following the original
        implementation.

    verbose: bool, default=False
        Whether to print additional information during initialization and fitting.

    apply_pca: bool, default=True
        Whether to apply PCA on the data before pair construction. Ignored when ``distance="precomputed"``.

    intermediate: bool, default=False
        Whether to return intermediate state of the embedding during optimization.
        If True, returns a series of embedding during different stages of optimization.

    intermediate_snapshots: list[int], optional
        The index of step where an intermediate snapshot of the embedding is taken.
        If intermediate sets to True, the default value will be [0, 10, 30, 60, 100, 120, 140, 170, 200, 250, 300, 350, 450]
        Steps must be nonempty, strictly increasing integers between 0 and the
        total number of iterations. For shorter runs, provide steps in that range.

    random_state: int, optional
        Random state for the pacmap instance.
        Setting random state is useful for repeatability.

    save_tree: bool, default=False
        Whether to save the annoy index tree after finding the nearest neighbor pairs.
        Default to False for memory saving. Setting this option to True can make `transform()` method faster.

    low_dist_thres [NEW FOR LocalMAP]: float, default=10
        The Proximal Cluster Distance Commons, the acceptance distance threshold for selecting local FP with distance no 
        larger than the average low-dimension distance among all nearest clusters pair.
        Default to 10 based on observation.
        
    knn_backend: str, default="faiss"
        The backend library to use for Nearest Neighbor search. Options: 'annoy', 'faiss', 'voyager'.
        'faiss' is the default and generally faster. 'annoy' and 'voyager' are also available.
        Ignored when ``distance="precomputed"``.

    numba_threads: int or None, default=None
        Number of Numba workers used during fitting, pair sampling and transform.
        None preserves the calling thread's current Numba setting. A positive
        integer must not exceed the pool configured by NUMBA_NUM_THREADS.
        The previous setting is restored after each call, including on errors.
        This does not control nearest-neighbor backends or BLAS/PCA workers.
    '''
    def __init__(self,
                    n_components=2,
                    n_neighbors=10,
                    MN_ratio=0.5,
                    FP_ratio=2.0,
                    pair_neighbors=None,
                    pair_MN=None,
                    pair_FP=None,
                    distance="euclidean",
                    lr=1.0,
                    num_iters=(100, 100, 250),
                    verbose=False,
                    apply_pca=True,
                    intermediate=False,
                    intermediate_snapshots=[
                        0, 10, 30, 60, 100, 120, 140, 170, 200, 250, 300, 350, 450],
                    random_state=None,
                    save_tree=False,
                    low_dist_thres=10,
                    knn_backend="faiss",
                    numba_threads=None
                    ):
            super().__init__(n_components, n_neighbors, MN_ratio, FP_ratio, pair_neighbors, pair_MN, pair_FP,
                            distance, lr, num_iters, verbose, apply_pca, intermediate, intermediate_snapshots, 
                            random_state, save_tree, knn_backend, numba_threads)
            self.low_dist_thres = low_dist_thres
            
    @_limit_numba_threads
    def fit(self, X, init=None, save_pairs=True):
        '''Projects a high dimensional dataset into a low-dimensional embedding, without returning the output.

        Parameters
        ---------
        X: numpy.ndarray
            The high-dimensional dataset that is being projected. 
            An embedding will get created based on parameters of the PaCMAP instance.

        init: str, optional
            One of ['pca', 'random']. Initialization of the embedding, default='pca'.
            If 'pca', then the low dimensional embedding is initialized to the PCA mapped dataset.
            If 'random', then the low dimensional embedding is initialized with a Gaussian distribution.

        save_pairs: bool, optional
            Whether to save the pairs that are sampled from the dataset. Useful for reproducing results.
        '''

        X = np.copy(X).astype(np.float32)
        init = self._check_precomputed(X, init)
        # Preprocess the dataset
        n, dim = X.shape
        if n <= 0:
            raise ValueError("The sample size must be larger than 0")
        X, pca_solution, tsvd, self.xmin, self.xmax, self.xmean = preprocess_X(
            X, self.distance, self.apply_pca, self.verbose, self.random_state, dim, self.n_components)
        self.tsvd_transformer = tsvd
        self.pca_solution = pca_solution
        # Deciding the number of pairs
        self.decide_num_pairs(n)
        print_verbose(
            "LocalMAP(n_neighbors={}, n_MN={}, n_FP={}, distance={}, "
            "lr={}, n_iters={}, apply_pca={}, opt_method='adam', "
            "verbose={}, intermediate={}, low_dist_threshold={}, seed={}, knn_backend={})".format(
                self.n_neighbors,
                self.n_MN,
                self.n_FP,
                self.distance,
                self.lr,
                self.num_iters,
                self.apply_pca,
                self.verbose,
                self.intermediate,
                self.low_dist_thres,
                _RANDOM_STATE,
                self.knn_backend
            ), self.verbose
        )
        # Sample pairs
        self.sample_pairs(X, self.save_tree)
        self.num_instances = X.shape[0]
        self.num_dimensions = X.shape[1]
        # Initialize and Optimize the embedding
        self.embedding_, self.intermediate_states, self.pair_neighbors, self.pair_MN, self.pair_FP = localmap(
            X,
            self.n_components,
            self.pair_neighbors,
            self.pair_MN,
            self.pair_FP,
            self.lr,
            self.num_iters,
            init,
            self.verbose,
            self.intermediate,
            self.intermediate_snapshots,
            pca_solution,
            self.low_dist_thres,
            self.tsvd_transformer
        )
        if not save_pairs:
            self.del_pairs()
        return self