import itertools
import numpy as np
import torch
import scipy
import copy
from tqdm import tqdm
import functools
import inspect

def merge_and_track_positions(lists):
    """
    Merge multiple lists into a single sorted list (removing duplicates),
    and return the positions (indices) of each element of the original lists 
    in this merged list.
    """
    merged_list = sorted(set(el for lst in lists for el in lst))
    list_positions = [[merged_list.index(el) for el in lst] for lst in lists]
    return merged_list, list_positions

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

# Hermite polynomials
def Hermite_polynomial(n, x): # Probabilists’ H_n(x) via physicists' He_n
    He_n = torch.special.hermite_polynomial_h(x / torch.sqrt(torch.tensor(2.0, device=x.device, dtype=x.dtype)), n)
    fact_n = torch.exp(torch.lgamma(torch.tensor(n + 1.0, device=x.device, dtype=x.dtype)))
    return (2.0 ** (-0.5 * n)) * He_n / fact_n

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
                 disable_progress = True,
                 disable_printing = True):
    h = T/M
    pi_M = np.round(np.arange(0, T+h, h), decimals=3).tolist()
    t = torch.arange(h, T+h, h)
    
    Lambda, Lambda_n_compressed, Lambda_fact_prod = create_Lambda(P, M, d)
    Lambda_fact_prod = torch.from_numpy(Lambda_fact_prod).to(device)
    Lambda_n01 = create_Lambda_n01(Lambda_n_compressed)
    
    def filter_hermite(hermite_dict, Lambda_n01_j):
        return hermite_dict[:, Lambda_n01_j[0], Lambda_n01_j[1]].reshape(N, -1, P)
    
    def create_hermite_dict(G, device = torch.device('cpu')):
        N = G.shape[0]
        hermite_dict = torch.zeros((N, P+1, M * d), dtype=torch.float32, device=device) 
        for p in range(0, P+1):
            k = 0
            for i in range(M):
                for j in range(d):
                    hermite_dict[:, p, k] = Hermite_polynomial(p, G[:, j, i])
                    k += 1 
        return hermite_dict
    
    def compute_YZ_q_1(hermite_dict, Y_q, Z_q):
        Y_q_1, Z_q_1 = torch.zeros((N, M), dtype=torch.float32, device=device), torch.zeros((N, d, M), dtype=torch.float32, device=device)
        for j in range(0, M):
            Lambda_np = np.array(Lambda)
            mask_Y = torch.from_numpy((np.sum(Lambda_np[:, (j+1)*d:], axis=-1) == 0).astype(int)).to(device)
            a = torch.sum(mask_Y*d_a*X_T, dim=-1)
            b = h * torch.squeeze(torch.sum(f_BSDE(t, Y_q[:, :(j+1)], Z_q[:, :, :(j+1)]), dim=-1), dim=-1)
            Y_q_1[:, j] = a-b
           
            for k in range(d):
                Lambda_n01_j = copy.deepcopy(Lambda_n01)
                mask_Z = torch.from_numpy((Lambda_np[:, j*d+k] > 0).astype(int)).to(device)
                for i in range(Lambda_n01_j[1].shape[0]):
                    if (Lambda_n01_j[1][i] == j*d+k) & (Lambda_n01_j[0][i] > 0) & (mask_Z[i//P].item() == 1) & (mask_Y[i//P].item() == 1):
                        Lambda_n01_j[0][i] = Lambda_n01_j[0][i] - 1
        
                hermite_sims_j_Z = filter_hermite(hermite_dict, Lambda_n01_j)
                Z_q_1[:, k, j] = torch.sqrt(torch.tensor(1/h))*torch.sum(mask_Y*mask_Z*d_a*torch.prod(hermite_sims_j_Z, dim=-1), dim=-1)
        return Y_q_1, Z_q_1
    
    
    Y_q, Z_q = torch.zeros((N, M, Ns), dtype=torch.float32), torch.zeros((N, d, M, Ns), dtype=torch.float32)
    
    pi, pi_pos = merge_and_track_positions([pi_xi, pi_M])
    
    Bm_all = torch.zeros((N, d, len(pi), Ns))
    for k in range(Ns):
        Bm_all[:, :, :, k] = simulate_bm(N, d, pi, device)
    
    Bm_xi = Bm_all[:, :, pi_pos[0], :]
    Bm_chaos = Bm_all[:, :, pi_pos[1], :]
    
    for q in tqdm(range(Q), disable = disable_progress):
        d_a_l = []
        for i in range(Ns):
            Bm_xi_i = Bm_xi[:, :, :, i].to(device)
            Bm_chaos_i = Bm_chaos[:, :, :, i].to(device)
            G = torch.diff(Bm_chaos_i, dim=-1)/torch.sqrt(torch.tensor(T/M)) 
        
            hermite_dict = create_hermite_dict(G, device)
            hermite_sims = filter_hermite(hermite_dict, Lambda_n01)
            
            X_T = torch.prod(hermite_sims, dim=-1)
            xi = functional_bm(Bm_xi_i)
        
            if q == 0:
                Y_q_1_i, Z_q_1_i = torch.zeros((N, M), dtype=torch.float32, device=device), torch.zeros((N, d, M), 
                                                                                                        dtype=torch.float32, 
                                                                                                        device=device)
            else:
                Y_q_1_i, Z_q_1_i = compute_YZ_q_1(hermite_dict, Y_q[:, :, i].to(device), Z_q[:, :, :, i].to(device))
                Y_q[:, :, i], Z_q[:, :, :, i] = Y_q_1_i.to("cpu"), Z_q_1_i.to("cpu")
            
            F_q = torch.unsqueeze(xi + h*torch.sum(f_BSDE(t, Y_q_1_i, Z_q_1_i), dim=-1), dim=-1)
            xi_F_prod_XT = F_q * X_T
            d_a_l.append(Lambda_fact_prod*torch.mean(xi_F_prod_XT, dim=0))
        # Coefficients of F^q
        d_a = torch.mean(torch.stack(d_a_l), dim=0)
        
        if not disable_printing:
            print(f"Y_{{{q}}} = {d_a[0].item():.6f}, Z_{{{q}}} = {(torch.sqrt(torch.tensor(1/h)) * d_a[1].item()):.6f}")
            
    return d_a[0].item(), torch.sqrt(torch.tensor(1/h))*d_a[1:(d+1)]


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

    This version *does not* hard-code model parameters. It:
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






















def get_Br_options_old(f_BSDE: callable, option_name: str, option_func: callable, option_parameters: dict,
                   pi_xi: list, params: dict, params_Br: dict, n_attemps: int, device="cuda"):
    """
    Compute Briand et al estimates of Y0 and Z0 for a given (possibly path-dependent) option, under the BS model.

    Args:
        option_name (str): Name of the option (for display/logging purposes).
        option_func (callable): Payoff function mapping simulated BM paths to payoffs.
        option_parameters (dict): Dictionary mapping parameter names (e.g. "K", "L") to arrays of values.
        pi_xi (list): Time grid (subgrid of pi_M) at which to evaluate the payoff function.
                      This determines the shape of the Brownian motion input to the payoff.
        params (dict): Model parameters:
            - "r"     : risk-free rate
            - "sigma" : volatility
            - "mu"    : drift (often set to r for risk-neutral)
            - "T"     : maturity
            - "S0"    : initial asset price
            - "d"     : dimension of the Brownian motion
        device (str): PyTorch device, e.g., "cuda" or "cpu".

    Returns:
        (torch.Tensor, torch.Tensor):
            - Y0_MC_tensor: Monte Carlo estimate of the option price Y_0 for each parameter combination.
            - Z0_MC_tensor: Monte Carlo estimate of Z_0 for each parameter combination, 
                            computed by finite difference w.r.t. S0.
    """


    
    # Unpack model parameters
    r, sigma, mu, T, S0, d = params["r"], params["sigma"], params["mu"], params["T"], params["S0"], params["d"]
    Q, P, N, Ns, M = params_Br["Q"], params_Br["P"], params_Br["N"], params_Br["Ns"], params_Br["M"]

    print(f"Computing solutions for P = {P} and M = {M}")
    
    f_BSDE           = functools.partial(f_BSDE, r=r, mu=mu, sigma=sigma)

    # pi_xi is the time grid at which we evaluate the path-dependent payoff
    payoff_function = option_func

    # Extract parameter names and grids
    param_names  = list(option_parameters.keys())
    param_values = [np.asarray(option_parameters[name]) for name in param_names]
    param_shape  = [len(values) for values in param_values]

    # Output tensors: shape = (*param_shape,) for Y0 and Z0
    Y0_Br_tensor = torch.zeros(*param_shape, dtype=torch.float32)
    Z0_Br_tensor = torch.zeros(*param_shape, dtype=torch.float32)

    total = int(np.prod(param_shape)) if param_shape else 1
    for param_index_tuple in tqdm(
        np.ndindex(*param_shape) if param_shape else [()],
        total=total,
        desc=f"Computing Briand et al approximation for {option_name}",
        bar_format='{l_bar}{bar:20}{r_bar}'
    ):
        # Current parameter combination
        current_kwargs = {name: param_values[i][param_index_tuple[i]]
                          for i, name in enumerate(param_names)}

        # Partially bind the payoff with fixed parameters
        payoff           = functools.partial(payoff_function, mu=mu, sigma=sigma, T=T, S0=S0,           **current_kwargs)

        # Store results for each batch:
        # [:,0] → base payoff, [:,1] → payoff with S0+ε, [:,2] → payoff with S0-ε
        Br_tensor_n = torch.zeros((n_attemps, 2), dtype=torch.float32)

        with torch.no_grad():
            for n in range(n_attemps):
                Y0, Z0 = Briand_et_al(Q, P, N, Ns, M, d, T, f_BSDE, payoff, pi_xi, device, True, True)
                Br_tensor_n[n, 0], Br_tensor_n[n, 1] = Y0, Z0.item()

        # Average across MC batches
        Br_mean = torch.mean(Br_tensor_n, dim=0)

        # Y0 is the base payoff mean, Z0 is approximated via central finite difference
        Y0_Br_tensor[param_index_tuple] = Br_mean[0]
        Z0_Br_tensor[param_index_tuple] = Br_mean[1]

    return Y0_Br_tensor, Z0_Br_tensor
