"""
Module for Spectral Clustering, a graph-based machine learning algorithm
"""

import heat as ht
import math
import torch
from typing import Callable, Tuple, Union
from heat.core.dndarray import DNDarray
from heat.core.linalg import reigh


class SpectralClustering(ht.ClusteringMixin, ht.BaseEstimator):
    """
    Spectral clustering of large memory-distributed arrays.

    Attributes
    ----------
    n_clusters : int, optional
        Number of clusters to fit
    eigen_solver : str, default='randomized'
        The eigenvalue decomposition strategy to use.
            - 'randomized' : Use a randomized algorithm to compute the approximate eigenvalues and eigenvectors.
            - 'lanczos' : Use Lanczos iterations to reduce the Laplacian matrix size before applying the torch eigenvalue solver.
    n_components : int, optional
        Number of components to use for the embedding. If None, it is set to ``n_clusters``
    random_state : int, optional
        Random seed for reproducibility. If None, no random seed is set.
    gamma : float, default=1.0
        Kernel coefficient sigma for 'rbf', ignored for affinity='euclidean'
    affinity : str or callable, default='rbf'
        How to construct the similarity (affinity) matrix.
            - 'rbf' : construct the similarity matrix using a radial basis function (RBF) kernel.
            - 'euclidean' : construct the similarity matrix as euclidean distance.
            - 'precomputed' : interpret ``X`` as precomputed affinity matrix. Must be a finite, symmetric, non-negative ``DNDarray`` of shape ``(n_samples, n_samples)``; copied internally before diagonal removal.
            - callable : a function that takes a data matrix of shape ``(n_samples, n_features)`` and returns a finite, symmetric, non-negative ``DNDarray`` affinity matrix of shape ``(n_samples, n_samples)``; copied internally before diagonal removal.
    laplacian : str, default='fully_connected'
        How to calculate the graph laplacian (affinity)
        Currently supported : 'fully_connected', 'eNeighbour'
    threshold : float
        Threshold for affinity matrix if laplacian='eNeighbour'
        Ignored for laplacian='fully_connected'
    boundary : str
        How to interpret threshold: 'upper', 'lower'
        Ignored for laplacian='fully_connected'
    reigh_rank : int, default: 100
        number of samples for randomized eigenvalue decomposition. Only used if eigen_solver='randomized'.
        It must hold :math:`reigh_rank >= n_clusters`. If ``n_clusters`` is None (automatic selection of number of clusters),
        ``reigh_rank`` gives an upper bound on the number of clusters that can be found. Therefore, reigh_rank should
        be set high enough to capture the expected number of clusters in that case.
    reigh_n_oversamples : int, default: 10
        number of oversamples for randomized eigenvalue decomposition. Only used if ``eigen_solver``='randomized'. Default is 10.
    reigh_power_iter : int, default: 0
        number of power iterations for randomized eigenvalue decomposition. Only used if eigen_solver='randomized'.
        Consider increasing this value if the eigen-spectrum of the Laplacian decays slowly.
    lanczos_n_iter : int, default: 300
        number of Lanczos iterations for Eigenvalue decomposition. Only used if eigen_solver='lanczos'.
    assign_labels: str, default='kmeans'
         The strategy to use to assign labels in the embedding space.
    affinity_matrix_ : DNDarray of shape (n_samples, n_samples)
        Affinity matrix used for clustering. Available only after calling ``fit``.
    **params: dict
          Parameter dictionary for the assign_labels estimator
    """

    def __init__(
        self,
        n_clusters: Union[int, None] = None,
        eigen_solver: str = "randomized",
        n_components: Union[int, None] = None,
        random_state: Union[int, None] = None,
        gamma: float = 1.0,
        affinity: Union[str, Callable] = "rbf",
        laplacian: str = "fully_connected",
        threshold: float = 1.0,
        boundary: str = "upper",
        reigh_rank: int = 100,
        reigh_n_oversamples: int = 10,
        reigh_power_iter: int = 0,
        lanczos_n_iter: int = 300,
        assign_labels: str = "kmeans",
        **params,
    ):
        self.n_clusters = n_clusters
        self.eigen_solver = eigen_solver
        self.n_components = n_components
        self.random_state = random_state
        self.gamma = gamma
        self.affinity = affinity
        self.laplacian = laplacian
        self.threshold = threshold
        self.boundary = boundary
        self.lanczos_n_iter = lanczos_n_iter
        self.assign_labels = assign_labels
        self.reigh_n_oversamples = reigh_n_oversamples
        self.reigh_power_iter = reigh_power_iter
        self.reigh_rank = reigh_rank

        self.__validate_solver_and_cluster_params()

        if assign_labels == "kmeans":
            self._cluster = ht.cluster.KMeans(**params)

        self.__build_laplacian()

        # in-place properties
        self._labels = None

    def __validate_solver_and_cluster_params(self):
        if self.eigen_solver not in ["lanczos", "randomized"]:
            raise NotImplementedError(
                f"Currently only 'lanczos' and 'randomized' eigen_solver are supported, but got '{self.eigen_solver}' as input."
            )
        if self.eigen_solver == "randomized" and self.reigh_rank < (
            self.n_clusters if self.n_clusters is not None else 1
        ):
            raise ValueError("reigh_rank must be at least equal to n_clusters")
        if self.assign_labels != "kmeans":
            raise NotImplementedError(
                "Other Label Assignment Algorithms are currently not available"
            )

    def __laplacian_state(self):
        return (self.affinity, self.gamma, self.laplacian, self.threshold, self.boundary)

    def __invalidate_fitted_state(self):
        self._labels = None
        for attr in ("affinity_matrix_", "n_features_in_", "_cluster_centers"):
            if hasattr(self, attr):
                delattr(self, attr)

    def __validate_affinity(self, aff: DNDarray, n_samples: int):
        if not isinstance(aff, DNDarray):
            raise ValueError(f"Affinity matrix must be a ht.DNDarray, got {type(aff)}.")
        if aff.ndim != 2 or aff.shape != (n_samples, n_samples):
            raise ValueError(
                f"Affinity matrix must have shape {(n_samples, n_samples)}, got {aff.shape}."
            )
        if aff.is_distributed() and aff.split != 0:
            raise NotImplementedError(f"Distribution along axis {aff.split} is not supported yet.")
        if not ht.isfinite(aff).all().item():
            raise ValueError("Affinity matrix must contain only finite values.")
        if ht.any(aff < 0).item():
            raise ValueError("Affinity matrix must be non-negative.")
        aff_cmp = aff if aff.larray.is_floating_point() else aff.astype(ht.float64)
        aff_t = aff_cmp.T.resplit(aff_cmp.split) if aff_cmp.is_distributed() else aff_cmp.T
        if not ht.allclose(aff_cmp, aff_t):
            raise ValueError("Affinity matrix must be symmetric.")

    def __build_laplacian(self):
        if self.affinity == "rbf":
            sig = math.sqrt(1 / (2 * self.gamma))
            self._laplacian = ht.graph.Laplacian(
                lambda x: ht.spatial.rbf(x, sigma=sig, quadratic_expansion=True),
                definition="norm_sym",
                mode=self.laplacian,
                threshold_key=self.boundary,
                threshold_value=self.threshold,
            )
        elif self.affinity == "euclidean":
            self._laplacian = ht.graph.Laplacian(
                lambda x: ht.spatial.cdist(x, quadratic_expansion=True),
                definition="norm_sym",
                mode=self.laplacian,
                threshold_key=self.boundary,
                threshold_value=self.threshold,
            )
        elif self.affinity == "precomputed":

            def _precomputed_affinity(x):
                self.__validate_affinity(x, x.shape[0])
                return x.copy()

            self._laplacian = ht.graph.Laplacian(
                _precomputed_affinity,
                definition="norm_sym",
                mode=self.laplacian,
                threshold_key=self.boundary,
                threshold_value=self.threshold,
            )
        elif callable(self.affinity):
            affinity_fn = self.affinity

            def _callable_affinity(x):
                aff = affinity_fn(x)
                self.__validate_affinity(aff, x.shape[0])
                return aff.copy()

            self._laplacian = ht.graph.Laplacian(
                _callable_affinity,
                definition="norm_sym",
                mode=self.laplacian,
                threshold_key=self.boundary,
                threshold_value=self.threshold,
            )
        else:
            raise NotImplementedError("Other kernels currently not supported")

        self._laplacian_config = self.__laplacian_state()

    def __sync_laplacian(self):
        if self.__laplacian_state() != self._laplacian_config:
            self.__build_laplacian()
            self.__invalidate_fitted_state()

    def set_params(self, **params):
        """
        Set the parameters of this estimator and synchronize internal graph state.

        Parameters
        ----------
        **params : dict
            Estimator parameters.

        Returns
        -------
        self : SpectralClustering
            Estimator instance.
        """
        old_laplacian_state = self.__laplacian_state()
        old_fit_state = (
            self.n_clusters,
            self.n_components,
            self.eigen_solver,
            self.assign_labels,
            self.reigh_rank,
            self.reigh_n_oversamples,
            self.reigh_power_iter,
            self.lanczos_n_iter,
        )

        super().set_params(**params)
        self.__validate_solver_and_cluster_params()

        new_fit_state = (
            self.n_clusters,
            self.n_components,
            self.eigen_solver,
            self.assign_labels,
            self.reigh_rank,
            self.reigh_n_oversamples,
            self.reigh_power_iter,
            self.lanczos_n_iter,
        )
        if self.__laplacian_state() != old_laplacian_state:
            self.__build_laplacian()
            self.__invalidate_fitted_state()
        elif new_fit_state != old_fit_state:
            self.__invalidate_fitted_state()

        return self

    @property
    def labels_(self) -> DNDarray:
        """
        Returns labels of each point.
        """
        return self._labels

    def __deterministic_vector_sign_flip(self, embedding: DNDarray) -> DNDarray:
        """
        Flip signs of each eigenvector (row) so the largest-magnitude entry is positive.
        """
        max_vals = ht.max(embedding, axis=1, keepdims=True)
        min_vals = ht.min(embedding, axis=1, keepdims=True)
        signs = (max_vals >= -min_vals).astype(embedding.dtype) * 2 - 1
        return embedding * signs

    def __spectral_embedding(
        self,
        x: DNDarray,
        n_components: Union[int, None] = None,
        eigen_solver: str = "randomized",
        norm_laplacian: bool = True,
        drop_first: bool = True,
        return_affinity: bool = False,
    ) -> Union[DNDarray, Tuple[DNDarray, DNDarray]]:
        """
        Returns the embedding (eigenvectors) of the graph's Laplacian matrix.

        Parameters
        ----------
        x : DNDarray
            Sample Matrix for which the embedding should be calculated
        n_components : int, optional
            Number of components to use for the embedding. If ``n_components`` is None, it will be set to ``SpectralClustering.n_clusters``.
        eigen_solver : str, default: `randomized`
            Eigenvalue decomposition strategy to use.
        norm_laplacian : bool, default=True
            Whether to use the normalized Laplacian
        drop_first : bool, default=True
            Whether to drop the smallest eigenvalue and corresponding eigenvector.
        return_affinity : bool, default=False
            If True, also return the affinity matrix constructed from ``x``.

        See Also
        --------
        :func:`heat.linalg.lanczos`
        :func:`heat.linalg.reigh`
        """
        self.__sync_laplacian()

        effective_n_components = n_components if n_components is not None else self.n_clusters
        if effective_n_components is not None:
            if effective_n_components < 1:
                raise ValueError(f"n_components must be at least 1, got {effective_n_components}.")
            n_required = (effective_n_components + 1) if drop_first else effective_n_components
            if n_required > x.shape[0]:
                raise ValueError(
                    f"Requested {n_required} eigenvectors (n_components={effective_n_components}, "
                    f"drop_first={drop_first}), which exceeds the number of samples ({x.shape[0]})."
                )
            if eigen_solver == "lanczos" and n_required > self.lanczos_n_iter:
                raise ValueError(
                    f"Requested {n_required} eigenvectors (n_components={effective_n_components}, "
                    f"drop_first={drop_first}), which exceeds lanczos_n_iter ({self.lanczos_n_iter})."
                )
        if return_affinity:
            L, dd, affinity_matrix = self._laplacian.construct(
                x, return_diag=True, return_affinity=True
            )
        else:
            L, dd = self._laplacian.construct(x, return_diag=True)

        # After sklearn.manifold._spectral_embedding.py
        # https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/manifold/_spectral_embedding.py#L295

        # Eigenvalue and -vector calculation
        if eigen_solver == "randomized":
            # determine how many eigenvalues to request from reigh
            if self.n_clusters is None:
                n_required = (
                    ((n_components + 1) if drop_first else n_components)
                    if n_components is not None
                    else 0
                )
                n_eigenvalues = max(min(self.reigh_rank, L.shape[0]), n_required)
            else:
                if n_components is None:
                    n_components = self.n_clusters
                n_eigenvalues = (n_components + 1) if drop_first else n_components
            # Shift L_sym (spectrum in [0, 2]) to 2I - L_sym in-place so reigh computes
            # the smallest eigenvalues of L_sym first without allocating a copy of L
            L *= -1.0
            if norm_laplacian:
                L.fill_diagonal(1.0)

            # compute the randomized eigenvalue decomposition
            # NB: ht.linalg.reigh returns eigenvalues in descending order,
            # so 2.0 - eval recovers the smallest eigenvalues of L in ascending order
            eval, evec = reigh(
                L,
                n_eigenvalues=n_eigenvalues,
                n_oversamples=self.reigh_n_oversamples,
                power_iter=self.reigh_power_iter,
            )
            eval = 2.0 - eval

            # assess n_clusters from spectral gap if not specified by user
            if self.n_clusters is None:
                eval_gap = eval[: min(self.reigh_rank, eval.shape[0])]
                diff = eval_gap[1:] - eval_gap[:-1]
                tmp = ht.argmax(diff).item()
                self.n_clusters = tmp + 1
            if n_components is None:
                n_components = self.n_clusters

            # select the smallest n_components (plus 1 if dropping first)
            n_select = (n_components + 1) if drop_first else n_components
            embedding = evec.T[:n_select]

        #  Lanczos Algorithm
        elif eigen_solver == "lanczos":
            v0 = ht.full(
                (L.shape[0],),
                fill_value=1.0 / math.sqrt(L.shape[0]),
                dtype=L.dtype,
                split=0,
                device=L.device,
            )
            V, T = ht.lanczos(L, self.lanczos_n_iter, v0)

            # Calculate eigenvalues and eigenvectors of symmetric tridiagonal matrix T
            # T and V are replicated (split=None), and eigh returns eigenvalues in ascending order
            eval, evec = torch.linalg.eigh(T.larray)

            # Set n_clusters to spectral gap, if it is not defined by the user
            if self.n_clusters is None:
                diff = eval[1:] - eval[:-1]
                tmp = torch.argmax(diff).item()
                self.n_clusters = tmp + 1
            # n_components = n_clusters if not specified
            if n_components is None:
                n_components = self.n_clusters
            n_select = (n_components + 1) if drop_first else n_components

            # Project only the selected eigenvectors back to the original space: y = V @ evec[:, :n_select]
            embedding = ht.array((V.larray @ evec[:, :n_select]).T, device=L.device, comm=L.comm)
        else:
            raise NotImplementedError(
                f"Eigenvalue decomposition method {eigen_solver} is not supported. Supported methods are 'randomized' and 'lanczos'."
            )

        if norm_laplacian:
            # recover u = D^-1/2 x from the eigenvector output x
            embedding = embedding / dd

        embedding = self.__deterministic_vector_sign_flip(embedding)

        if drop_first:
            out = embedding[1:n_select].T
        else:
            out = embedding[:n_select].T

        if return_affinity:
            return out, affinity_matrix
        return out

    def fit(self, x: DNDarray, y=None):
        """
        Clusters dataset X via spectral embedding.
        Computes the low-dim representation by calculation of the spectral embedding (eigenvectors corresponding to the lowest `n_clusters` eigenvalues) of the
        graph laplacian computed from the similarity matrix. Similarity metrics for adjacency
        calculations are supported via :func:`heat.spatial.distance`.

        See :func:`__spectral_embedding` for more details on the decomposition of the graph laplacian.

        Parameters
        ----------
        x : DNDarray
            Training instances to cluster. Shape = (n_samples, n_features)
        y : Ignored
            Not used, present for API consistency by convention.

        See Also
        --------
        :func:`__spectral_embedding`
        """
        self.__sync_laplacian()

        # input sanitation
        if not isinstance(x, DNDarray):
            raise ValueError(f"input needs to be a ht.DNDarray, but was {type(x)}")
        if x.ndim != 2:
            raise ValueError(f"Expected 2D array, got {x.ndim}D array instead.")
        if self.affinity == "precomputed" and x.shape[0] != x.shape[1]:
            raise ValueError(f"Precomputed affinity matrix must be square, got shape {x.shape}.")
        if x.is_distributed() and x.split != 0:
            raise NotImplementedError(f"Distribution along axis {x.split} is not supported yet.")
        if self.affinity != "precomputed":
            self.n_features_in_ = x.shape[1]
        if self.random_state is not None:
            ht.random.seed(self.random_state)
        # Embed dataset into lower-dimensional eigenvector space
        components, self.affinity_matrix_ = self.__spectral_embedding(
            x,
            n_components=self.n_components,
            eigen_solver=self.eigen_solver,
            drop_first=False,
            return_affinity=True,
        )
        params = self._cluster.get_params()
        params["n_clusters"] = self.n_clusters
        self._cluster.set_params(**params)
        self._cluster.fit(components)
        self._labels = self._cluster.labels_
        self._cluster_centers = self._cluster.cluster_centers_

        return self

    def fit_predict(self, x: DNDarray, y=None) -> DNDarray:
        """
        Fit the model to the data and return the labels.

        Parameters
        ----------
        x : DNDarray
            Training instances to cluster. Shape = (n_samples, n_features)
        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        DNDarray
            Labels of each point.
        """
        self.fit(x, y=y)
        return self.labels_

    def predict(self, x: DNDarray) -> DNDarray:
        """
        Return the label each sample in X belongs to.
        X is transformed to the low-dim representation by calculation of the embedding (eigenvectors corresponding to the lowest `n_clusters` eigenvalues) of
        the graph laplacian from the similarity matrix. Inference of labels is done by extraction of the closest
        centroid of the n_clusters eigenvectors from the previously fitted clustering algorithm (kmeans).

        Parameters
        ----------
        x : DNDarray
            New data to predict. Shape = (n_samples, n_features). Not supported when ``affinity='precomputed'``.

        Warning
        -------
        Caution: Calculation of the low-dim representation requires some time!

        """
        self.__sync_laplacian()

        # input sanitation
        if self.affinity == "precomputed":
            raise NotImplementedError("predict is not supported when affinity='precomputed'.")
        if self._labels is None:
            raise ValueError(
                "This SpectralClustering instance is not fitted yet. Call 'fit' before using 'predict'."
            )
        if not isinstance(x, DNDarray):
            raise ValueError(f"input needs to be a ht.DNDarray, but was {type(x)}")
        if x.ndim != 2:
            raise ValueError(f"Expected 2D array, got {x.ndim}D array instead.")
        if x.is_distributed() and x.split != 0:
            raise NotImplementedError(f"Distribution along axis {x.split} is not supported yet.")

        components = self.__spectral_embedding(
            x, n_components=self.n_components, eigen_solver=self.eigen_solver, drop_first=False
        )
        return self._cluster.predict(components)
