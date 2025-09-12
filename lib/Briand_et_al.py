import itertools
import numpy as np
import torch
import copy
from tqdm import tqdm
import functools
import inspect
from WienerChaosExpansion import create_Lambda, create_Lambda_n01, Hermite_polynomial, merge_and_track_positions

def simulate_bm(n_samples, d, pi, device):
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

def Briand_et_al(Q, P, N, Ns, M, d, T, f_BSDE, functional_bm, pi_xi, 
                 device=torch.device('cpu'), 
                 disable_progress=True,
                 disable_printing=True):
    
    """
    This function implements the numerical method for BSDEs of Briand et al (2014)
    """

    # time step for chaos grid
    h = T / M
    # chaos time grid and its torch version for driver evals
    pi_M = np.round(np.arange(0, T + h, h), decimals=3).tolist()
    t = torch.arange(h, T + h, h)

    # build chaos multi-index tables and normalization constants
    Lambda, Lambda_n_compressed, Lambda_fact_prod = create_Lambda(P, M, d)
    Lambda_fact_prod = torch.from_numpy(Lambda_fact_prod).to(device)
    Lambda_n01 = create_Lambda_n01(Lambda_n_compressed)

    # pick needed Hermite entries for a given (n0,n1) spec
    def filter_hermite(hermite_dict, Lambda_n01_j):
        return hermite_dict[:, Lambda_n01_j[0], Lambda_n01_j[1]].reshape(N, -1, P)

    # precompute all Hermites H_p(G_{j,i}) up to order P for each (i,j)
    def create_hermite_dict(G, device=torch.device('cpu')):
        N = G.shape[0]
        hermite_dict = torch.zeros((N, P + 1, M * d), dtype=torch.float32, device=device)
        for p in range(0, P + 1):
            k = 0
            for i in range(M):
                for j in range(d):
                    hermite_dict[:, p, k] = Hermite_polynomial(p, G[:, j, i])
                    k += 1
        return hermite_dict

    # one Y/Z update given current q-iterates and the outer-scope d_a, X_T
    def compute_YZ_q_1(hermite_dict, Y_q, Z_q):
        Y_q_1 = torch.zeros((N, M), dtype=torch.float32, device=device)
        Z_q_1 = torch.zeros((N, d, M), dtype=torch.float32, device=device)

        for j in range(0, M):
            # mask indices whose support lies in intervals <= j (for Y-update)
            Lambda_np = np.array(Lambda)
            mask_Y = torch.from_numpy((np.sum(Lambda_np[:, (j + 1) * d:], axis=-1) == 0).astype(int)).to(device)

            # Y: <F^q, X_T^a> restricted by mask_Y − h * driver integral up to t_j
            a = torch.sum(mask_Y * d_a * X_T, dim=-1)
            b = h * torch.squeeze(torch.sum(f_BSDE(t, Y_q[:, :(j + 1)], Z_q[:, :, :(j + 1)]), dim=-1), dim=-1)
            Y_q_1[:, j] = a - b

            # Z: adjust multi-index to account for one derivative on (j,k), same mask logic
            for k in range(d):
                Lambda_n01_j = copy.deepcopy(Lambda_n01)
                mask_Z = torch.from_numpy((Lambda_np[:, j * d + k] > 0).astype(int)).to(device)
                for i in range(Lambda_n01_j[1].shape[0]):
                    if (Lambda_n01_j[1][i] == j * d + k) and (Lambda_n01_j[0][i] > 0) \
                       and (mask_Z[i // P].item() == 1) and (mask_Y[i // P].item() == 1):
                        Lambda_n01_j[0][i] = Lambda_n01_j[0][i] - 1

                hermite_sims_j_Z = filter_hermite(hermite_dict, Lambda_n01_j)
                Z_q_1[:, k, j] = torch.sqrt(torch.tensor(1 / h)) * torch.sum(
                    mask_Y * mask_Z * d_a * torch.prod(hermite_sims_j_Z, dim=-1), dim=-1
                )
        return Y_q_1, Z_q_1

    # store q-iterates for each seed (Ns)
    Y_q = torch.zeros((N, M, Ns), dtype=torch.float32)
    Z_q = torch.zeros((N, d, M, Ns), dtype=torch.float32)

    # merge payoff and chaos grids, keep positions to split later
    pi, pi_pos = merge_and_track_positions([pi_xi, pi_M])

    # simulate all Brownian paths once for all seeds
    Bm_all = torch.zeros((N, d, len(pi), Ns))
    for k in range(Ns):
        Bm_all[:, :, :, k] = simulate_bm(N, d, pi, device)

    # split BM for payoff evaluation and for chaos increments
    Bm_xi = Bm_all[:, :, pi_pos[0], :]
    Bm_chaos = Bm_all[:, :, pi_pos[1], :]

    # fixed-point iterations q = 0,...,Q-1
    for q in tqdm(range(Q), disable=disable_progress):
        d_a_l = []  # accumulate per-seed coefficient estimates

        for i in range(Ns):
            # pick seed i and move to device
            Bm_xi_i = Bm_xi[:, :, :, i].to(device)
            Bm_chaos_i = Bm_chaos[:, :, :, i].to(device)

            # Gaussian inputs for chaos basis: normalized increments
            G = torch.diff(Bm_chaos_i, dim=-1) / torch.sqrt(torch.tensor(T / M))

            # Hermite polynomials table and selection for X_T^a construction
            hermite_dict = create_hermite_dict(G, device)
            hermite_sims = filter_hermite(hermite_dict, Lambda_n01)

            # X_T^a (all chaos basis functions at terminal time)
            X_T = torch.prod(hermite_sims, dim=-1)

            # payoff for this path-set
            xi = functional_bm(Bm_xi_i)

            # q = 0: start with zeros (matching the scheme)
            if q == 0:
                Y_q_1_i = torch.zeros((N, M), dtype=torch.float32, device=device)
                Z_q_1_i = torch.zeros((N, d, M), dtype=torch.float32, device=device)
            else:
                # q > 0: compute next Y,Z using previous iterates (closure uses d_a, X_T)
                Y_q_1_i, Z_q_1_i = compute_YZ_q_1(
                    hermite_dict, Y_q[:, :, i].to(device), Z_q[:, :, :, i].to(device)
                )
                # keep latest iterates on CPU (saves GPU memory)
                Y_q[:, :, i], Z_q[:, :, :, i] = Y_q_1_i.to("cpu"), Z_q_1_i.to("cpu")

            # F^q = xi + \int g(t, Y^q, Z^q) dt (Riemann sum on chaos grid)
            F_q = torch.unsqueeze(xi + h * torch.sum(f_BSDE(t, Y_q_1_i, Z_q_1_i), dim=-1), dim=-1)

            # project onto chaos basis → coefficients d_a per seed i
            xi_F_prod_XT = F_q * X_T
            d_a_l.append(Lambda_fact_prod * torch.mean(xi_F_prod_XT, dim=0))

        # average coefficients across seeds (Ns)
        d_a = torch.mean(torch.stack(d_a_l), dim=0)

        if not disable_printing:
            print(f"Y_{{{q}}} = {d_a[0].item():.6f}, Z_{{{q}}} = {(torch.sqrt(torch.tensor(1 / h)) * d_a[1].item()):.6f}")

    # return Y0 and Z0 (first d chaos coeffs turned into Z via 1/sqrt(h))
    return d_a[0].item(), torch.sqrt(torch.tensor(1 / h)) * d_a[1:(d + 1)]



def _select_kwargs(func, params_dict):
    """Filter `params_dict` to only the keys that `func` accepts."""
    sig = inspect.signature(func)
    accepted = set(sig.parameters.keys())
    return {k: v for k, v in params_dict.items() if k in accepted}

def _to_device(obj, device):
    """Recursively move torch.Tensors inside a (nested) structure to `device`."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = type(obj)
        return t(_to_device(v, device) for v in obj)
    return obj

def get_Br_options(
    f_BSDE: callable,
    option_name: str,
    option_func: callable,
    option_parameters: dict,
    pi_xi: list,
    params: dict,
    params_Br: dict,
    n_attemps: int,
    device: str = "cuda",
):
    """
    Compute Briand et al. estimates of Y0 and Z0 for a given (possibly path-dependent) option, under the BS model.

    This function *does not* hard-code model parameters. It:
      • selectively forwards only the kwargs each function accepts;
      • allows `params` to contain many extras (ignored unless needed);
      • moves tensor-valued kwargs to `device` automatically.
    """

    # Basic grid/method params (kept explicit)
    Q = params_Br["Q"]; P = params_Br["P"]; N = params_Br["N"]; Ns = params_Br["Ns"]; M = params_Br["M"]

    # Try to determine d (dimension) and T (maturity) flexibly
    # d: prefer explicit in params, else infer from S0 length if available
    if "d" in params:
        d = int(params["d"])
    elif "S0" in params:
        S0_val = params["S0"]
        d = int(len(S0_val)) if not isinstance(S0_val, torch.Tensor) else int(S0_val.numel())
    else:
        raise ValueError("Cannot infer `d`. Please include `d` in `params` or provide `S0` with length d.")

    # T: prefer explicit in params, else take last time in pi_xi
    if "T" in params:
        T = float(params["T"])
    else:
        T = float(pi_xi[-1])

    # Build a *bound* BSDE driver that only receives what it accepts
    driver_base_kwargs = _select_kwargs(f_BSDE, params | {"T": T})
    driver_base_kwargs = _to_device(driver_base_kwargs, device)
    f_BSDE_bound = functools.partial(f_BSDE, **driver_base_kwargs)

    # Payoff function reference (we'll bind per-parameter-combo later)
    payoff_function = option_func

    # Extract parameter names and grids
    param_names  = list(option_parameters.keys())
    param_values = [np.asarray(option_parameters[name]) for name in param_names]
    param_shape  = [len(values) for values in param_values]

    # Output tensors: shape = (*param_shape,) for Y0 and Z0
    Y0_Br_tensor = torch.zeros(*param_shape, dtype=torch.float32)
    Z0_Br_tensor = torch.zeros((*param_shape, d), dtype=torch.float32)

    total = int(np.prod(param_shape)) if param_shape else 1
    for param_index_tuple in tqdm(
        np.ndindex(*param_shape) if param_shape else [()],
        total=total,
        desc=f"Computing Briand et al approximation for {option_name}",
        bar_format='{l_bar}{bar:20}{r_bar}'
    ):
        # Current parameter combination as kwargs for the payoff
        current_kwargs = {name: param_values[i][param_index_tuple[i]]
                          for i, name in enumerate(param_names)}

        # Compose the full candidate kwargs for the payoff:
        # include the global params and the per-grid parameters, plus T.
        payoff_candidate_kwargs = (params | current_kwargs | {"T": T})
        # Filter to what payoff_function actually accepts, move tensors to device
        payoff_kwargs = _select_kwargs(payoff_function, payoff_candidate_kwargs)
        payoff_kwargs = _to_device(payoff_kwargs, device)

        # Partially bind payoff function
        payoff = functools.partial(payoff_function, **payoff_kwargs)

        # Store results for each attempt: [:,0] → Y0, [:,1:] → Z0 (length d)
        Br_tensor_n = torch.zeros((n_attemps, d + 1), dtype=torch.float32)

        with torch.no_grad():
            for n in range(n_attemps):
                # Briand_et_al is assumed to consume (Q, P, N, Ns, M, d, T, f_BSDE, payoff, pi_xi, device, ...)
                Y0, Z0 = Briand_et_al(Q, P, N, Ns, M, d, T, f_BSDE_bound, payoff, pi_xi, device, True, True)
                Br_tensor_n[n, 0]   = Y0
                Br_tensor_n[n, 1:]  = Z0  # expect shape (d,)

        # Average across attempts
        Br_mean = torch.mean(Br_tensor_n, dim=0)
        Y0_Br_tensor[param_index_tuple] = Br_mean[0]
        Z0_Br_tensor[param_index_tuple] = Br_mean[1:]

    return Y0_Br_tensor, Z0_Br_tensor