import os
import ast
import math
import copy
import itertools
import functools

import numpy as np
import torch
from tqdm import tqdm

from WienerChaosExpansion import WienerChaos, simulate_multivariate_standard_normal


def check_cuda_memory():
        # Check if CUDA is available
    if torch.cuda.is_available():
        # Get the device (assuming you want to check the first GPU)
        device = torch.device("cuda:0")
        
        # Get total GPU memory
        total_memory = torch.cuda.get_device_properties(device).total_memory
        
        # Get allocated memory
        allocated_memory = torch.cuda.memory_allocated(device)
        
        # Get cached memory
        reserved_memory = torch.cuda.memory_reserved(device)
        
        # Calculate free memory
        free_memory = total_memory - reserved_memory
        
        # Convert bytes to GB
        total_memory_gb = total_memory / (1024 ** 3)
        allocated_memory_gb = allocated_memory / (1024 ** 3)
        reserved_memory_gb = reserved_memory / (1024 ** 3)
        free_memory_gb = free_memory / (1024 ** 3)
        
        print(f"Total GPU memory: {total_memory_gb:.2f} GB")
        print(f"Allocated GPU memory: {allocated_memory_gb:.2f} GB")
        print(f"Reserved GPU memory: {reserved_memory_gb:.2f} GB")
        print(f"Free GPU memory: {free_memory_gb:.2f} GB")
    else:
        print("CUDA is not available.")


def extract_function_names_from_file(filepath: str) -> list[str]:
    """
    Parse the given Python file and return a list of all top-level function names defined in it.

    Args:
        filepath: Path to the .py file to inspect.
    Returns:
        A list of function names as strings.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        source = f.read()
    
    tree = ast.parse(source, filename=filepath)
    function_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            function_names.append(node.name)
    return function_names

def get_coefficients_chaos_options(option_name: str, option_func: callable, option_parameters: dict, 
                                   params_wc: dict, params_xi: dict, n_samples = int(1e5), n_MC = 1000, device="cuda"):
    """
    Compute chaos expansion coefficients for a given option, in a fully generic way.

    Args:
        option_name (str):
            Name of the option (used only for progress bar description).
        option_func (callable):
            Payoff function that maps simulated Brownian motion paths to payoff values.
            Must accept keyword arguments for all parameters in params_xi and option_parameters.
        option_parameters (dict):
            Dictionary mapping parameter names (e.g. "K", "L") to arrays of values to evaluate.
        params_wc (dict):
            Dictionary of parameters to initialize the WienerChaos object.
            Must contain the keys required by WienerChaos.__init__ (e.g. "P", "pi_M", "pi_xi", "d", "T").
        params_xi (dict):
            Dictionary of model parameters to pass to the payoff function (e.g. "r", "sigma", "S0").
        device (str):
            Device to run computations on, e.g., "cuda" or "cpu".

    Returns:
        torch.Tensor:
            Tensor of shape (*param_shape, num_chaos_terms) containing chaos expansion coefficients
            for each combination of option parameters.
    """
    print(f"Computing chaos coefficients for P = {params_wc['P']} and M = {params_wc['M']}")
    # Instantiate WienerChaos using all parameters from params_wc + device
    wc_kwargs = {**params_wc}
    wc_kwargs["device"] = device
    wienerchaos = WienerChaos(**wc_kwargs)

    # Store reference to the payoff function
    payoff_function = option_func

    # Extract option parameter names and value grids
    param_names  = list(option_parameters.keys())
    param_values = [np.asarray(option_parameters[name]) for name in param_names]
    param_shape  = [len(values) for values in param_values]

    # Number of chaos terms (length of Lambda)
    num_chaos_terms = len(wienerchaos.Lambda)

    # Output tensor for chaos coefficients, indexed by option parameter combination
    chaos_coeffs_tensor = torch.zeros(*param_shape, num_chaos_terms, dtype=torch.float32)

    # Total number of parameter combinations
    total_combinations = int(np.prod(param_shape)) if param_shape else 1

    # Loop over all combinations of option parameters
    for param_index_tuple in tqdm(
        np.ndindex(*param_shape) if param_shape else [()],
        total=total_combinations,
        desc=f"Coefficients for {option_name}",
        bar_format="{l_bar}{bar:10}{r_bar:30}"
    ):
        # Extract current option parameter values for this combination
        current_param_values = {
            name: param_values[i][param_index_tuple[i]]
            for i, name in enumerate(param_names)
        }

        # Merge model parameters (params_xi) with current option parameters
        payoff_params = {**current_param_values, **params_xi}

        # Bind all parameters to the payoff function
        payoff_with_params = functools.partial(payoff_function, **payoff_params)

        # Monte Carlo estimation of chaos coefficients
        coeff_vector = wienerchaos.get_coeffs_chaos_expansion(
            n_samples,   # number of samples per batch
            n_MC,       # number of batches
            payoff_with_params,
            True
        )

        # Ensure torch tensor and correct shape
        coeff_vector = torch.as_tensor(coeff_vector, dtype=torch.float32).reshape(num_chaos_terms)

        # Store the coefficients in the correct position of the output tensor
        chaos_coeffs_tensor[param_index_tuple] = coeff_vector

    return chaos_coeffs_tensor



def get_MC_options(option_name: str, option_func: callable, option_parameters: dict,
                   pi_xi: list, params: dict, device="cuda", n_MC = 100, n_samples = int(1e6)):
    """
    Compute Monte Carlo estimates of Y0 and Z0 for a given (possibly path-dependent) option, under the BS model.
    Notice that this gives us a baseline for the case of pricing and hedging an option under the BS model in the linear BSDE case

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

    # pi_xi is the time grid at which we evaluate the path-dependent payoff
    payoff_function = option_func

    # Extract parameter names and grids
    param_names  = list(option_parameters.keys())
    param_values = [np.asarray(option_parameters[name]) for name in param_names]
    param_shape  = [len(values) for values in param_values]

    # Output tensors: shape = (*param_shape,) for Y0 and Z0
    Y0_MC_tensor = torch.zeros(*param_shape, dtype=torch.float32)
    Z0_MC_tensor = torch.zeros(*param_shape, dtype=torch.float32)

    # Finite difference step for S0 → to approximate ∂Y/∂S0 for Z0
    epsilon    = 1e-4
    # Number of Monte Carlo batches and samples per batch
    # Risk-neutral discount factor
    discount   = float(np.exp(-r * T))

    total = int(np.prod(param_shape)) if param_shape else 1
    for param_index_tuple in tqdm(
        np.ndindex(*param_shape) if param_shape else [()],
        total=total,
        desc=f"Computing Monte Carlo approximation for {option_name}"
    ):
        # Current parameter combination
        current_kwargs = {name: param_values[i][param_index_tuple[i]]
                          for i, name in enumerate(param_names)}

        # Partially bind the payoff with fixed parameters
        payoff           = functools.partial(payoff_function, mu=r, sigma=sigma, T=T, S0=S0,           **current_kwargs)
        payoff_eps_plus  = functools.partial(payoff_function, mu=r, sigma=sigma, T=T, S0=S0+epsilon,   **current_kwargs)
        payoff_eps_minus = functools.partial(payoff_function, mu=r, sigma=sigma, T=T, S0=S0-epsilon,   **current_kwargs)

        # Store results for each MC batch:
        # [:,0] → base payoff, [:,1] → payoff with S0+ε, [:,2] → payoff with S0-ε
        MC_tensor_n = torch.zeros(n_MC, 3, dtype=torch.float32)

        with torch.no_grad():
            for n in range(n_MC):
                # Simulate BM paths on pi_xi grid
                _, bm, _ = simulate_multivariate_standard_normal(n_samples, d, pi_xi, [T], device)

                # Evaluate payoff at S0, S0+ε, and S0-ε
                xi       = payoff(bm)
                xi_plus  = payoff_eps_plus(bm)
                xi_minus = payoff_eps_minus(bm)

                # Discount and store means for this batch
                MC_tensor_n[n, 0] = torch.mean(xi)       * discount
                MC_tensor_n[n, 1] = torch.mean(xi_plus)  * discount
                MC_tensor_n[n, 2] = torch.mean(xi_minus) * discount

        # Average across MC batches
        MC_mean = torch.mean(MC_tensor_n, dim=0)

        # Y0 is the base payoff mean, Z0 is approximated via central finite difference
        Y0_MC_tensor[param_index_tuple] = MC_mean[0]
        Z0_MC_tensor[param_index_tuple] = sigma * (MC_mean[1] - MC_mean[2]) / (2 * epsilon)

    return Y0_MC_tensor, Z0_MC_tensor




def get_ratio_errors_truncation_options(option_name: str, option_func: callable, option_coefficients, option_parameters: dict, 
                                   params_wc: dict, params_xi: dict, n_samples = int(1e5), n_MC = 1000, eps = 1e-4, device="cuda"):

    # Instantiate WienerChaos using all parameters from params_wc + device
    wc_kwargs = {**params_wc}
    wc_kwargs["device"] = device
    wienerchaos = WienerChaos(**wc_kwargs)

    # Store reference to the payoff function
    payoff_function = option_func

    # Extract option parameter names and value grids
    param_names  = list(option_parameters.keys())
    param_values = [np.asarray(option_parameters[name]) for name in param_names]
    param_shape  = [len(values) for values in param_values]

    # Output tensor for errors, indexed by option parameter combination
    ratio_errors = torch.zeros(*param_shape, dtype=torch.float32)
    errors = torch.zeros(*param_shape, dtype=torch.float32)

    # Total number of parameter combinations
    total_combinations = int(np.prod(param_shape)) if param_shape else 1

    # Loop over all combinations of option parameters
    for param_index_tuple in tqdm(
        np.ndindex(*param_shape) if param_shape else [()],
        total=total_combinations,
        desc=f"Errors for chaos truncation, M: {len(params_wc['pi_M'])-1}, P: {params_wc['P']}, for {option_name}",
        bar_format="{l_bar}{bar:10}{r_bar:30}"
    ):
        # Extract current option parameter values for this combination
        current_param_values = {
            name: param_values[i][param_index_tuple[i]]
            for i, name in enumerate(param_names)
        }

        # Merge model parameters (params_xi) with current option parameters
        payoff_params = {**current_param_values, **params_xi}

        # Bind all parameters to the payoff function
        payoff_with_params = functools.partial(payoff_function, **payoff_params)

        d_a = option_coefficients[param_index_tuple].to(device)
        
        # Monte Carlo estimation of error
        error, norm = 0, 0
        for _ in range(n_MC):
            xi_chaos, xi = wienerchaos.sample_chaos_approx(n_samples, d_a, payoff_with_params)
            error, norm = error + torch.mean((xi_chaos-xi)**2).item(), norm + torch.mean((xi)**2).item()
        error, norm = error/n_MC, norm/n_MC

        # Store the coefficients in the correct position of the output tensor
        errors[param_index_tuple] = error
        ratio_errors[param_index_tuple] = error/(eps+norm)

    return errors, ratio_errors

