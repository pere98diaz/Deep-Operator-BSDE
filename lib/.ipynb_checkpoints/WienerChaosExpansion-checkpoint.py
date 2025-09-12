import numpy as np
import scipy
import itertools
from tqdm import tqdm
import copy
import torch

######### Utility functions ########################################################

def merge_and_track_positions(lists):
    """
    Merge multiple lists into a single sorted list (removing duplicates),
    and return the positions (indices) of each element of the original lists 
    in this merged list.
    """
    merged_list = sorted(set(el for lst in lists for el in lst))
    list_positions = [[merged_list.index(el) for el in lst] for lst in lists]
    return merged_list, list_positions

def add_and_sort_unique(my_list, element):
    """
    Return a copy of `my_list` with `element` inserted if not already present.
    The result is sorted in ascending order.
    """
    new_list = my_list.copy()
    if element not in new_list:
        new_list.append(element)
        new_list.sort()
    return new_list

######### Brownian motion simulations ###############################################

def simulate_multivariate_standard_normal(n_samples, d, pi, device):
    """
    Simulate d-dimensional Brownian motion at given time grid `pi`.

    Args:
        n_samples: number of Monte Carlo paths
        d: Brownian dimension
        pi: list/array of time points [t0,...,tN]
        device: torch device

    Returns:
        bm: tensor of shape (n_samples, d, len(pi)), Brownian motion values
            at all time points in pi.
    """
    # Cast grid to tensor
    pi_torch = torch.as_tensor(pi, dtype=torch.float32, device=device)

    # Δt intervals and their square roots
    dt = torch.diff(pi_torch)        # (len(pi)-1,)
    sqrt_dt = torch.sqrt(dt)

    # Generate increments ~ N(0, Δt)
    norm_sim = torch.randn((n_samples, d, len(pi)-1), device=device, dtype=torch.float32)
    DeltaBm_intervals = norm_sim * sqrt_dt

    # Build Brownian path by cumulative sum of increments
    bm = torch.cat(
        (
            torch.zeros((n_samples, d, 1), dtype=torch.float32, device=device), # B0=0
            torch.cumsum(DeltaBm_intervals, dim=-1),
        ),
        dim=-1,
    )
    return bm

    
def simulate_gB(n_samples, d, pi_M, ti_m, device):
    """
    Simulate Brownian motion, its increments, and integrals against 
    indicator basis functions for times `ti_m`.

    Args:
        pi_M: torch tensor of the truncation grid [0=t0,...,tM=T]
        ti_m: torch tensor of evaluation times

    Returns:
        gB: tensor of shape (len(ti_m), n_samples, d, M),
            integrals of indicator basis functions against Brownian motion up to each t in ti_m.
        DeltaBm: tensor of shape (n_samples, d, len(ti_m)-1),
            Brownian increments between successive ti_m (None if only 1 evaluation time).
    """
    # Merge pi_M and ti_m into a common grid
    pi_ti = [x for x in pi_M if x <= max(ti_m)]
    pi_ti_m, pos_pi_ti_m = merge_and_track_positions([pi_ti, ti_m])
    M = len(pi_M) - 1

    # Generate increments on the merged grid
    norm_sim = torch.randn((n_samples, d, len(pi_ti_m)-1), device=device, dtype=torch.float32)
    DeltaBm_intervals = norm_sim * torch.sqrt(torch.diff(torch.as_tensor(pi_ti_m, dtype=torch.float32, device=device)))

    # Build BM on pi_ti_m
    bm = torch.cat(
        (torch.zeros((n_samples, d, 1), dtype=torch.float32, device=device),
         torch.cumsum(DeltaBm_intervals, dim=-1)),
        dim=-1,
    )

    # Initialize gB container
    gB = torch.zeros((len(ti_m), n_samples, d, M), device=device, dtype=torch.float32)

    # For each evaluation time, compute integrals against indicator basis
    for k, t in enumerate(ti_m):
        if t > 0:
            # Keep pi_M nodes ≤ t, insert t if needed
            pi_ti_filt = add_and_sort_unique([x for x in pi_ti if x <= t], t)

            # Mapping from value to position in merged grid
            pos_dict = {val: i for i, val in enumerate(pi_ti_m)}
            positions = [pos_dict[x] for x in pi_ti_filt]

            # BM restricted to those positions
            bm_M = bm[:, :, positions]
            bm_M_diff = torch.diff(bm_M, dim=-1)
            idx = len(positions) - 1

            # Normalize increments by sqrt(Δt) of pi_M
            gB[k, :, :, :(idx)] = bm_M_diff[:, :, :] / torch.sqrt(torch.diff(
                torch.as_tensor(pi_M, dtype=torch.float32, device=device)))[:idx]

    # Compute Brownian increments between successive ti_m (if >1)
    if len(ti_m) > 1:
        DeltaBm = torch.diff(bm[:, :, pos_pi_ti_m[1]], dim=-1)
        return gB, DeltaBm
    else:
        return gB


############## Chaos expansion utilities ##################################################################


def create_Lambda(P, N, d):
    """
    Arguments:
    P: truncation of the chaos expansion
    N: number of elements in the truncation of the basis of L2([0,T]; R) and time step of the Euler discretization
    d: dimension of the Brownian motion

    Returns:
    # Lambda - seq_aa: a list with all possible combinations (a_1,...,a_Md)
    # Lambda_n - seq_a: Lambda but with each element a_j replaced by [a_j, j]
    # Lambda_fact_prod: the factorials a! defined as a! = prod_{i=1}^{Md} a_i for a=(a_1,...,a_Md)
    """

    Lambda_n = []
    for k in range(P+1): 
        for c in itertools.combinations(range(k + N*d - 1), N*d - 1):
            # Reverse the list before appending
            reversed_list = [b - a - 1 for a, b in zip((-1,) + c, c + (k + N*d - 1,))][::-1]
            Lambda_n.append(reversed_list)
    
    Lambda = copy.deepcopy(Lambda_n)
    
    # The factorials a!
    Lambda_fact, Lambda_fact_prod = np.zeros((len(Lambda_n), N*d), dtype="float32"), np.zeros(len(Lambda_n), dtype="float32")
    
    for k in range(len(Lambda_n)):
        for m in range(N*d):
            Lambda_fact[k, m] = scipy.special.factorial(Lambda_n[k][m])
            Lambda_fact_prod[k] = np.prod(Lambda_fact[k, :])
    for k in range(len(Lambda_n)):
        for n in range(N*d):
            Lambda_n[k][n] = [Lambda_n[k][n]]
            Lambda_n[k][n].append(n) 
    
    # We only consider the non-constant terms
    Lambda_n_compressed = []
    for k in range(len(Lambda_n)):
        l_comp = [sublist for sublist in Lambda_n[k] if sublist[0] != 0]
        while len(l_comp) < P:
            l_comp.append([0,0])
        Lambda_n_compressed.append(l_comp)
    
    return Lambda, Lambda_n_compressed, Lambda_fact_prod

def create_Lambda_n01(Lambda_n_compressed):
    """
    Arguments:
    Lambda_n_compressed: defined earlier

    Returns:
    Lambda_n01: a list of two arrays with the set of indices of Lambda_n flatten
    """    
    Lambda_n_np = np.array(Lambda_n_compressed).reshape(-1, np.array(Lambda_n_compressed).shape[-1])
    Lambda_n01 = [Lambda_n_np[:, 0], Lambda_n_np[:, 1]]
    return Lambda_n01



#################### Hermite polynomials ############################################
def Hermite_polynomial(n, x):
    """
    Compute probabilists' Hermite polynomial H_n(x).
    """
    scaled_x = x / torch.sqrt(torch.tensor([2.0], device=x.device))
    He_n = torch.special.hermite_polynomial_h(scaled_x, n)
    fact_n = torch.exp(torch.lgamma(torch.tensor(n + 1.0, device=x.device)))
    return (2 ** (-n / 2)) * He_n / fact_n


########### WienerChaos class ##############################################################

class WienerChaos:
    def __init__(self, P, pi_M, pi_xi, d, T, device):
        """
        P:  chaos truncation order (max polynomial degree)
        pi_M: list[float]  grid (including 0) used to define the indicator basis on [0,T];
              len(pi_M) = M+1, intervals = M
        pi_xi: list[float] grid at which the terminal functional xi depends on B
               (not necessarily contained in pi_M; we’ll merge grids)
        d:  Brownian dimension
        T:  time horizon
        device: torch device ('cpu' or 'cuda:X')

        This class precomputes:
          - factorial products of multi-indices for chaos
          - index structures for evaluating Hermite products
          - merged grid & positions so we can simulate once and reuse
        """
        self.P, self.pi_M, self.pi_xi, self.d, self.T = P, pi_M, pi_xi, d, T
        self.device = device

        # Torch copy of pi_M on device; shape (M+1,)
        self.pi_M_torch = torch.as_tensor(self.pi_M, dtype=torch.float32, device=self.device)

        # Δt on pi_M (interval lengths); shape (M,)
        self.dt_M = torch.diff(self.pi_M_torch)

        # Merge pi_M and pi_xi into a single sorted grid without duplicates
        # and remember where each original list lands inside the merged grid.
        # Example: pi_M_xi = sorted(set(pi_M ∪ pi_xi))
        #          pi_M_pos[i] = index of pi_M[i] inside pi_M_xi
        #          pi_xi_pos[j] = index of pi_xi[j] inside pi_M_xi
        self.pi_M_xi, pi_M_xi_pos = merge_and_track_positions([pi_M, pi_xi])
        self.pi_M_pos = torch.as_tensor(pi_M_xi_pos[0], device=self.device, dtype=torch.long)
        self.pi_xi_pos = torch.as_tensor(pi_M_xi_pos[1], device=self.device, dtype=torch.long)

        # Number of basis intervals M (pi_M has M+1 points)
        self.M = len(pi_M) - 1

        # Chaos multi-indices (CPU numpy → later moved to torch where needed)
        self.Lambda, self.Lambda_n_compressed, self.Lambda_fact_prod = create_Lambda(P, self.M, d)
        # Factorial products a! as torch tensor on device; shape (|Lambda|,)
        self.Lambda_fact_prod = torch.from_numpy(self.Lambda_fact_prod).to(self.device)

        # Flattened (power, basis_index) view of Lambda_n_compressed
        # Lambda_n01[0] : powers a_j  (length |Lambda| * P)
        # Lambda_n01[1] : flat indices j in {0,...,M*d-1}  (same length)
        self.Lambda_n01 = create_Lambda_n01(self.Lambda_n_compressed)

        # Pre-store the above as torch index tensors to avoid moving/casting in hot loops
        # Used when evaluating X_T at time T (full set)
        self.Lambda_n01_t = (
            torch.as_tensor(self.Lambda_n01[0], device=self.device, dtype=torch.long),
            torch.as_tensor(self.Lambda_n01[1], device=self.device, dtype=torch.long),
        )

        # Compile the hot-path functions for speed (PyTorch 2.x)
        self.simulate_X_tm = torch.compile(self.simulate_X_tm_pre_compile)
        self.Hermite_polynomial = torch.compile(Hermite_polynomial)

        # Map multi-index vector (tuple) -> global Lambda index for O(1) lookup
        self._mi2idx = {tuple(mi): idx for idx, mi in enumerate(self.Lambda)}

    def _h_i(self, i: int, t: float) -> torch.Tensor:
        """
        h_i(t) = \int_0^t g_i(s) ds for g_i = 1_[t_i, t_{i+1}) / sqrt(dt_i).
        Returns a scalar tensor on self.device.
        """
        ti   = float(self.pi_M[i])
        tip1 = float(self.pi_M[i+1])
        dt_i = self.dt_M[i]  # tensor on device
        # (t ^ t_{i+1} - t_i)_+ / sqrt(dt_i)
        val = max(min(t, tip1) - ti, 0.0)
        return torch.tensor(val, device=self.device, dtype=torch.float32) / torch.sqrt(dt_i)

    def simulate_X_tm_pre_compile(self, gB, Lambda_n01m):
        """
        Build the chaos feature vector X_t for a given time t_m.

        Args:
          gB: (N, d, M) tensor
              gB[..., i] contains ∫_{t_i}^{t_{i+1}} 1_{[t_i,t_{i+1})}(s) dB_s / √Δt_i,
              i.e. normalized indicator-basis integrals up to t_m (already trimmed for t_m upstream).
              Internally we treat basis in time-major then dim-major order: (g_0^1,...,g_0^d, g_1^1,...)
          Lambda_n01m: tuple(index_powers, index_basis) as torch.long,
              flattened for the nonzero chaos terms at t_m (or None if t_m=0)

        Returns:
          X_tm: (N, num_terms_at_t_m) tensor of products of Hermite polynomials
                corresponding to the nonzero terms of the chaos at time t_m.
                (Each term is ∏_{p=1..P} H_{a_p}(g_{j_p}))
        """
        if Lambda_n01m is None:
            return None

        N, d, M = gB.shape

        # Flatten to time-major order: (N, M*d)
        # order: (g_0^1,...,g_0^d, g_1^1,...,g_1^d, ..., g_{M-1}^d)
        flat = gB.permute(0, 2, 1).reshape(N, M * d)

        # Stack Hermite polynomials for degrees 0..P along dim=1
        # hermite_dict: (N, P+1, M*d)
        herm_list = [self.Hermite_polynomial(p, flat).unsqueeze(1) for p in range(self.P + 1)]
        hermite_dict = torch.cat(herm_list, dim=1)

        # Advanced indexing:
        # pick the powers/basis needed by Lambda at t_m, then reshape to (..., P),
        # and multiply over the P dimension to get each chaos term value.
        # X_pre_prod_tm: (N, num_terms_at_t_m, P)
        X_pre_prod_tm = hermite_dict[:, Lambda_n01m[0], Lambda_n01m[1]].reshape(N, -1, self.P)

        # Product over the chaos degree dimension
        # X_tm: (N, num_terms_at_t_m)
        X_tm = torch.prod(X_pre_prod_tm, dim=2)
        return X_tm

    def get_coeffs_chaos_expansion(self, n_samples, n, xi, disable_progress=False):
        """
        Monte Carlo estimation of chaos coefficients d_a for xi(B_{pi_xi}).

        We simulate B on the merged grid pi_M_xi, then:
          - bm_xi = B restricted to pi_xi (for evaluating xi)
          - gB_M  = normalized indicator-basis integrals over pi_M intervals
          - X_T   = chaos basis at T (from gB_M)
          - d_a   = E[xi * X_T] * (a!)  (estimated over n batches)

        Args:
          n_samples: MC paths per batch
          n: number of batches
          xi: callable (bm_xi) -> (N,) tensor

        Returns:
          d_a: (|Lambda|,) torch tensor of chaos coefficients on device
        """
        # Accumulate per-batch estimates of E[xi * X_T] before multiplying by factorials
        d_a_pre_fact = torch.zeros((n, len(self.Lambda)), dtype=torch.float32, device=self.device)

        for k in tqdm(range(n), bar_format="{l_bar}{bar:10}{r_bar}", disable=disable_progress):
            # Simulate on merged grid so we can get both pi_M and pi_xi views consistently
            bm = simulate_multivariate_standard_normal(n_samples, self.d, self.pi_M_xi, self.device)

            # bm_xi: BM at pi_xi positions (N, d, len(pi_xi))
            bm_xi = bm[:, :, self.pi_xi_pos]

            # gB_M: normalized indicator-basis integrals on pi_M intervals
            #   raw increments over pi_M: diff(bm[:, :, pi_M_pos], dim=-1)
            #   normalize by sqrt(dt_M) to get standard normals
            gB_M = torch.diff(bm[:, :, self.pi_M_pos], dim=-1) / torch.sqrt(self.dt_M)

            # Chaos basis at T
            X_T = self.simulate_X_tm(gB_M, self.Lambda_n01_t)  # (N, |Lambda|)

            # Evaluate xi on bm_xi, then multiply with chaos basis and average
            samples_xi = xi(bm_xi)                              # (N,)
            xi_prod_XT = samples_xi.unsqueeze(-1) * X_T         # (N, |Lambda|)
            d_a_pre_fact[k, :] = xi_prod_XT.mean(dim=0)         # (|Lambda|,)

        # Multiply by factorial product a! to get final coefficients
        d_a = self.Lambda_fact_prod * d_a_pre_fact.mean(dim=0)  # (|Lambda|,)
        return d_a

    def sample_chaos_approx(self, n_samples, d_a, xi=None):
        """
        Draw samples of xi via its chaos approximation, optionally also draw true xi.

        Args:
          n_samples: number of MC samples
          d_a: (|Lambda|,) chaos coefficients
          xi: optional callable to evaluate the true xi for comparison

        Returns:
          samples_xi_chaos: (N,) chaos-approx samples of xi
          samples_xi (optional): (N,) true xi if xi is provided
        """
        bm = simulate_multivariate_standard_normal(n_samples, self.d, self.pi_M_xi, self.device)

        # Views for xi and for chaos basis
        bm_xi = bm[:, :, self.pi_xi_pos]
        gB_M  = torch.diff(bm[:, :, self.pi_M_pos], dim=-1) / torch.sqrt(self.dt_M)
        X_T   = self.simulate_X_tm(gB_M, self.Lambda_n01_t)          # (N, |Lambda|)

        # xi_chaos = sum_a d_a * X_T^a
        samples_xi_chaos = (d_a.unsqueeze(0) * X_T).sum(dim=1)       # (N,)

        if xi is not None:
            samples_xi = xi(bm_xi)                                   # (N,)
            return samples_xi_chaos, samples_xi
        else:
            return samples_xi_chaos

    def sample_X_tm(self, n_samples, ti_m, Lambda_n01m):
        """
        Evaluate chaos features X at a list of times ti_m.

        Args:
          n_samples: number of MC paths
          ti_m: list[float] times where X is evaluated
          Lambda_n01m: per-time filtered indices ((idx_pow, idx_basis) per t_m)

        Returns:
          X_ti: list of length len(ti_m) with X_{t_m}:
                X_ti[k] is (N, num_terms_at_t_m_k) or None if t_m=0
          DeltaBm: (N, d, len(ti_m)-1) Brownian increments between successive t_m
        """
        # Simulate both gB (indicator integrals) and ΔB(t_{k+1})-ΔB(t_k) on a grid
        gB, DeltaBm = simulate_gB(n_samples, self.d, self.pi_M, ti_m, self.device)

        # Build X at each requested time using the pre-filtered Lambda for that time
        if ti_m[0] > 0:
            X_ti = [self.simulate_X_tm(gB[k], Lambda_n01m[k]) for k in range(len(ti_m))]
        else:
            X_ti = [self.simulate_X_tm(gB[k], Lambda_n01m[k]) for k in range(1, len(ti_m))]
            X_ti.insert(0, None)

        return X_ti, DeltaBm

    def sigma_all_j(self, t: float, X_t: torch.Tensor):
        """
        Compute sigma^{j x a}(t, X_t) for *all* j=1..d and all chaos multi-indices 'a'
        that are present at time t (i.e., the columns of X_t).
    
        Args
        ----
        t    : float time; must be among the times passed to the most recent set_tm([...]).
        X_t  : (N, C_t) tensor of chaos features at time t; columns correspond to self.index_m[pos].
    
        Returns
        -------
        sigma : (N, d, C_t) tensor where sigma[:, j, k] = sigma^{(j+1) x a_k}(t, X_t),
                and a_k is the global Lambda index self.index_m[pos][k].
                If t == 0 (i.e., no features), returns None.
        """
        # Locate t in the last set_tm call
        if not hasattr(self, "ti_m"):
            raise RuntimeError("Call set_tm([...]) including 't' before sigma_all_j.")
        try:
            pos = self.ti_m.index(t)
        except ValueError:
            tol = 1e-10
            candidates = [idx for idx, tt in enumerate(self.ti_m) if abs(float(tt) - float(t)) <= tol]
            if not candidates:
                raise RuntimeError("t not found in self.ti_m; call set_tm([...]) including this t.")
            pos = candidates[0]
    
        idx_global_at_t = self.index_m[pos]  # numpy array length C_t with global Lambda indices
        if idx_global_at_t is None:
            # t=0 case: by convention X_t is None; sigma is None
            return None
    
        N, C_t = X_t.shape
        device = X_t.device
        dtype  = X_t.dtype
    
        # Output: (N, d, C_t)
        sigma = X_t.new_zeros((N, self.d, C_t))
    
        # Map global Lambda index -> column in X_t for O(1) lookup of x^b
        global_to_col = {int(gidx): ci for ci, gidx in enumerate(idx_global_at_t)}
    
        # Precompute h_i(t) for all i (vector of length M) on device/dtype
        h_vec = torch.stack([self._h_i(i, float(t)).to(device=device, dtype=dtype) for i in range(self.M)], dim=0)
    
        # Main accumulation:
        # For each column k (i.e., for each 'a' present at t), and for each time interval i and dim j,
        # if a_{(i,j)} > 0 then add x^{a - e_{(i,j)}} * h_i(t) to sigma[:, j, k].
        for col_k, gidx_a in enumerate(idx_global_at_t):
            a_vec = list(self.Lambda[int(gidx_a)])  # mutable copy of the multi-index
            # (Optional micro-opt): skip intervals i that are beyond t (no terms at this t anyway)
            # but it's harmless to iterate all M since missing x^b will just not be found in global_to_col.
    
            for i in range(self.M):
                base = i * self.d
                h_i_val = h_vec[i]
                # collect contributions for all j where a_{(i,j)} > 0
                for j0 in range(self.d):
                    if a_vec[base + j0] == 0:
                        continue
                    b_vec = a_vec.copy()
                    b_vec[base + j0] -= 1
                    b_idx = self._mi2idx.get(tuple(b_vec), None)
                    if b_idx is None:
                        continue
                    col_b = global_to_col.get(int(b_idx), None)
                    if col_b is None:
                        # b not present at time t (filtered out) -> contributes 0
                        continue
                    # Accumulate: sigma[:, j0, col_k] += x^{b} * h_i(t)
                    sigma[:, j0, col_k] += X_t[:, col_b] * h_i_val
    
        return sigma

    def set_tm(self, ti_m):
        """
        Prepare time-dependent chaos index structures for a list of times ti_m.

        For each t_m, we filter Lambda to keep only terms whose basis indices
        live in intervals up to (and including) the interval containing t_m,
        then store the flattened (powers, indices) as torch.long tensors.

        Also store:
          - positions_tm: index in pi_M_torch of the first gridpoint ≥ t_m
          - t_i_associated_t_m: the corresponding pi_M gridpoints for those positions
        """
        # For each t in ti_m, find the smallest index i s.t. pi_M_torch[i] >= t
        self.positions_tm = [
            torch.nonzero(self.pi_M_torch >= element, as_tuple=True)[0][0].item()
            for element in ti_m
        ]
        self.ti_m = ti_m
        self.t_i_associated_t_m = self.pi_M_torch[self.positions_tm]  # pi_M points aligned to ti_m

        self.Lambda_n01m, self.index_m = [], []
        self.Lambda_idx_m = []  # list of (idx0, idx1) torch index tensors per t_m

        for m, t_m in enumerate(ti_m):
            if t_m == 0:
                # Nothing before time 0
                self.Lambda_n01m.append(None)
                self.index_m.append(None)
                self.Lambda_idx_m.append(None)
            elif t_m == self.T:
                # At T we keep the full set
                self.Lambda_n01m.append(self.Lambda_n01)
                self.index_m.append(np.arange(0, len(self.Lambda), 1))
                idx0 = torch.as_tensor(self.Lambda_n01[0], device=self.device, dtype=torch.long)
                idx1 = torch.as_tensor(self.Lambda_n01[1], device=self.device, dtype=torch.long)
                self.Lambda_idx_m.append((idx0, idx1))
            else:
                # Filter out any chaos term that uses basis intervals beyond the one containing t_m
                # Basis flat index j ranges in {0,...,M*d-1}; time index is floor(j / d)
                cutoff = self.positions_tm[m] - 1  # intervals strictly before/including the one containing t_m

                Lambda_n_compressed_filt, index_filt = [], []
                for i in range(1, len(self.Lambda_n_compressed)):  # skip the trivial all-zero term
                    kill = False
                    for p in range(self.P):
                        a_p, j_p = self.Lambda_n_compressed[i][p]  # [power, flat_basis_index]
                        if a_p == 0:
                            continue  # padded slot; ignore
                        time_idx = j_p // self.d                   # convert flat to time-interval
                        if time_idx > cutoff:
                            kill = True
                            break
                    if not kill:
                        Lambda_n_compressed_filt.append(self.Lambda_n_compressed[i])
                        index_filt.append(i)

                # Flatten filtered structure for t_m and cache torch indices
                Ln01 = create_Lambda_n01(Lambda_n_compressed_filt)
                self.Lambda_n01m.append(Ln01)
                self.index_m.append(np.array(index_filt))
                idx0 = torch.as_tensor(Ln01[0], device=self.device, dtype=torch.long)
                idx1 = torch.as_tensor(Ln01[1], device=self.device, dtype=torch.long)
                self.Lambda_idx_m.append((idx0, idx1))
        
    








def create_Lambda_old(P, M, d):
    """
    Generate multi-indices for chaos expansion truncation.
    
    Args:
        P: max polynomial degree (chaos order)
        M: number of time intervals
        d: Brownian dimension
    
    Returns:
        Lambda: all compositions of degrees up to P into M*d parts
        Lambda_n_compressed: same, but compressed (remove zeros, pad to length P)
        Lambda_fact_prod: factorial products for each multi-index
    """
    
    Lambda_n = []
    
    # Generate all weak compositions of integers 0 to P into M*d non-negative integers
    # Each composition corresponds to one multi-index alpha = (a_0, ..., a_{M*d - 1})
    for k in range(P + 1):  # total degree from 0 to P
        for c in itertools.combinations(range(k + M*d - 1), M*d - 1):
            # Convert from "stars and bars" to explicit coefficient vector
            Lambda_n.append([b - a - 1 for a, b in zip((-1,) + c, c + (k + M*d - 1,))])
    
    # Keep a plain copy of the original multi-indices for reference
    Lambda = copy.deepcopy(Lambda_n)
    
    # Preallocate arrays for individual factorials and their product
    Lambda_fact = np.zeros((len(Lambda_n), M*d), dtype="float32")
    Lambda_fact_prod = np.zeros(len(Lambda_n), dtype="float32")
    
    # Compute a! = prod_j a_j!
    for k in range(len(Lambda_n)):
        for m in range(M*d):
            Lambda_fact[k, m] = scipy.special.factorial(Lambda_n[k][m])
        Lambda_fact_prod[k] = np.prod(Lambda_fact[k, :])
    
    # Attach index j to each a_j: convert a_j to [a_j, j]
    # This prepares the structure needed to later evaluate H_alpha
    for k in range(len(Lambda_n)):
        for n in range(M*d):
            Lambda_n[k][n] = [Lambda_n[k][n]]  # value
            Lambda_n[k][n].append(n)           # flat index (time-major)
    
    # Compress: only keep non-zero [a_j, j] pairs and pad to length P
    Lambda_n_compressed = []
    for k in range(len(Lambda_n)):
        # Discard zero terms
        l_comp = [sublist for sublist in Lambda_n[k] if sublist[0] != 0]
        # Pad with dummy [0, 0] pairs if needed
        while len(l_comp) < P:
            l_comp.append([0, 0])
        Lambda_n_compressed.append(l_comp)
    
    return Lambda, Lambda_n_compressed, Lambda_fact_prod


def create_Lambda_n01_old(Lambda_n_compressed):

    
    # Convert the nested list to a 2D NumPy array and reshape into a flat list of pairs
    # Shape becomes (N * P, 2) where N = len(Lambda_n_compressed)
    Lambda_n_np = np.array(Lambda_n_compressed).reshape(-1, np.array(Lambda_n_compressed).shape[-1])
    
    # Split the flattened pairs into two arrays:
    # - First column: powers (a_j)
    # - Second column: basis indices (j)
    Lambda_n01 = [Lambda_n_np[:, 0], Lambda_n_np[:, 1]]

    return Lambda_n01
