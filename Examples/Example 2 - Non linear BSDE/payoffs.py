import torch


######################################### Call options ######################################

def call_single(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    1d call option
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    # correlated Brownian increments
    bm_paths_corr = torch.matmul(L, bm_paths)
    # simulate GBM 
    St = S0*torch.exp((mu-0.5*sigma**2)*t + sigma*bm_paths_corr) 
    SiT = St[:, i, -1]
    payoff = torch.clamp(SiT - K, min=0.0)
    return payoff

def call_basket_weighted(bm_paths, K, alpha, mu, sigma, L, S0, T):
    """
    basket weighted call option
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    # correlated Brownian increments
    bm_paths_corr = torch.matmul(L, bm_paths)
    # simulate GBM 
    St = S0*torch.exp((mu-0.5*sigma**2)*t + sigma*bm_paths_corr) 
    payoff = torch.clamp(alpha*St[:, 0, -1] + (1-alpha)*St[:, 1, -1] - K, min=0.0)
    return payoff

def call_spread(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    spread call option
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    # correlated Brownian increments
    bm_paths_corr = torch.matmul(L, bm_paths)
    # simulate GBM 
    St = S0*torch.exp((mu-0.5*sigma**2)*t + sigma*bm_paths_corr) 
    if i == 0: spread = St[:, 0, -1] - St[:, 1, -1] 
    elif i == 1: spread = St[:, 1, -1] - St[:, 0, -1]
    payoff = torch.clamp(spread - K, min=0.0)
    return payoff

def call_max(bm_paths, K, mu, sigma, L, S0, T):
    """
    max call option
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    # correlated Brownian increments
    bm_paths_corr = torch.matmul(L, bm_paths)
    # simulate GBM 
    St = S0*torch.exp((mu-0.5*sigma**2)*t + sigma*bm_paths_corr) 
    payoff = torch.clamp(torch.max(St[:, 0, -1], St[:, 1, -1]) - K, min=0.0)
    return payoff

def call_min(bm_paths, K, mu, sigma, L, S0, T):
    """
    min weighted call option
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    # correlated Brownian increments
    bm_paths_corr = torch.matmul(L, bm_paths)
    # simulate GBM 
    St = S0*torch.exp((mu-0.5*sigma**2)*t + sigma*bm_paths_corr) 
    payoff = torch.clamp(torch.min(St[:, 0, -1], St[:, 1, -1]) - K, min=0.0)
    return payoff

def call_geometric(bm_paths, K, alpha, mu, sigma, L, S0, T):
    """
    geometric call option
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    # correlated Brownian increments
    bm_paths_corr = torch.matmul(L, bm_paths)
    # simulate GBM 
    St = S0*torch.exp((mu-0.5*sigma**2)*t + sigma*bm_paths_corr) 
    payoff = torch.clamp((St[:, 0, -1] ** alpha) * (St[:, 1, -1] ** (1 - alpha)) - K, min=0.0)
    return payoff

def call_ratio(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    ratio call option
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    # correlated Brownian increments
    bm_paths_corr = torch.matmul(L, bm_paths)
    # simulate GBM 
    St = S0*torch.exp((mu-0.5*sigma**2)*t + sigma*bm_paths_corr) 
    if i == 0: ratio = St[:, 0, -1] / St[:, 1, -1]
    elif i == 1: ratio = St[:, 1, -1] / St[:, 0, -1]
    payoff = torch.clamp(ratio - K, min=0.0)
    return payoff


######################################### Put options ######################################

def put_single(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    1d put option on asset i
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)                                  
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)     
    SiT = St[:, i, -1]
    payoff = torch.clamp(K - SiT, min=0.0)
    return payoff

def put_basket_weighted(bm_paths, K, alpha, mu, sigma, L, S0, T):
    """
    weighted basket put option (alpha * S1 + (1 - alpha) * S2)
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    payoff = torch.clamp(K - (alpha * St[:, 0, -1] + (1 - alpha) * St[:, 1, -1]), min=0.0)
    return payoff

def put_spread(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    spread put option on S_i - S_j (choose i=0 for S1-S2, i=1 for S2-S1)
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    if i == 0: spread = St[:, 0, -1] - St[:, 1, -1]
    elif i == 1: spread = St[:, 1, -1] - St[:, 0, -1]
    payoff = torch.clamp(K - spread, min=0.0)
    return payoff

def put_max(bm_paths, K, mu, sigma, L, S0, T):
    """
    put option on the maximum underlying: (K - max(S1_T, S2_T))^+
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    payoff = torch.clamp(K - torch.max(St[:, 0, -1], St[:, 1, -1]), min=0.0)
    return payoff

def put_min(bm_paths, K, mu, sigma, L, S0, T):
    """
    put option on the minimum underlying: (K - min(S1_T, S2_T))^+
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    payoff = torch.clamp(K - torch.min(St[:, 0, -1], St[:, 1, -1]), min=0.0)
    return payoff

def put_geometric(bm_paths, K, alpha, mu, sigma, L, S0, T):
    """
    geometric put option on (S1_T^alpha * S2_T^(1-alpha))
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    geom = (St[:, 0, -1] ** alpha) * (St[:, 1, -1] ** (1 - alpha))
    payoff = torch.clamp(K - geom, min=0.0)
    return payoff

def put_ratio(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    ratio put option on S1_T / S2_T
    """
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    if i == 0: ratio = St[:, 0, -1] / St[:, 1, -1]
    elif i == 1: ratio = St[:, 1, -1] / St[:, 0, -1]
    payoff = torch.clamp(K - ratio, min=0.0)
    return payoff



######################################### Asian options (arithmetic time-average) ######################################

def asian_call_single(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    1d Asian call option on asset i (arithmetic average over time)
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT_i = (T / N) * torch.sum(St[:, i, :], dim=-1)
    payoff = torch.clamp(AT_i - K, min=0.0)
    return payoff

def asian_put_single(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    1d Asian put option on asset i (arithmetic average over time)
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT_i = (T / N) * torch.sum(St[:, i, :], dim=-1)
    payoff = torch.clamp(K - AT_i, min=0.0)
    return payoff

def asian_call_basket_weighted(bm_paths, K, alpha, mu, sigma, L, S0, T):
    """
    weighted basket Asian call: alpha * A(S1) + (1 - alpha) * A(S2)
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    combo = alpha * AT1 + (1 - alpha) * AT2
    payoff = torch.clamp(combo - K, min=0.0)
    return payoff

def asian_put_basket_weighted(bm_paths, K, alpha, mu, sigma, L, S0, T):
    """
    weighted basket Asian put: alpha * A(S1) + (1 - alpha) * A(S2)
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    combo = alpha * AT1 + (1 - alpha) * AT2
    payoff = torch.clamp(K - combo, min=0.0)
    return payoff

def asian_call_spread(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    spread Asian call on A(S_i) - A(S_j); choose i=0 for A(S1)-A(S2), i=1 for A(S2)-A(S1)
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    if i == 0: spread = AT1 - AT2
    elif i == 1: spread = AT2 - AT1
    payoff = torch.clamp(spread - K, min=0.0)
    return payoff

def asian_put_spread(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    spread Asian put on A(S_i) - A(S_j); choose i=0 for A(S1)-A(S2), i=1 for A(S2)-A(S1)
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    if i == 0: spread = AT1 - AT2
    elif i == 1: spread = AT2 - AT1
    payoff = torch.clamp(K - spread, min=0.0)
    return payoff

def asian_call_max(bm_paths, K, mu, sigma, L, S0, T):
    """
    Asian call on max of time-averages: (max(A(S1), A(S2)) - K)^+
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    payoff = torch.clamp(torch.max(AT1, AT2) - K, min=0.0)
    return payoff

def asian_put_max(bm_paths, K, mu, sigma, L, S0, T):
    """
    Asian put on max of time-averages: (K - max(A(S1), A(S2)))^+
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    payoff = torch.clamp(K - torch.max(AT1, AT2), min=0.0)
    return payoff

def asian_call_min(bm_paths, K, mu, sigma, L, S0, T):
    """
    Asian call on min of time-averages: (min(A(S1), A(S2)) - K)^+
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    payoff = torch.clamp(torch.min(AT1, AT2) - K, min=0.0)
    return payoff

def asian_put_min(bm_paths, K, mu, sigma, L, S0, T):
    """
    Asian put on min of time-averages: (K - min(A(S1), A(S2)))^+
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    payoff = torch.clamp(K - torch.min(AT1, AT2), min=0.0)
    return payoff

def asian_call_geometric(bm_paths, K, alpha, mu, sigma, L, S0, T):
    """
    geometric Asian call on (A(S1)^alpha * A(S2)^(1-alpha))
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    geom = (AT1 ** alpha) * (AT2 ** (1 - alpha))
    payoff = torch.clamp(geom - K, min=0.0)
    return payoff

def asian_put_geometric(bm_paths, K, alpha, mu, sigma, L, S0, T):
    """
    geometric Asian put on (A(S1)^alpha * A(S2)^(1-alpha))
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    geom = (AT1 ** alpha) * (AT2 ** (1 - alpha))
    payoff = torch.clamp(K - geom, min=0.0)
    return payoff

def asian_call_ratio(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    ratio Asian call on A(S1) / A(S2)
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    if i == 0: ratio = AT1 / AT2
    elif i == 1: ratio = AT2 / AT1
    payoff = torch.clamp(ratio - K, min=0.0)
    return payoff

def asian_put_ratio(bm_paths, K, i, mu, sigma, L, S0, T):
    """
    ratio Asian put on A(S1) / A(S2)
    """
    N = bm_paths.shape[-1] - 1
    t = torch.linspace(0, T, bm_paths.shape[-1], device=bm_paths.device, dtype=bm_paths.dtype)
    bm_paths_corr = torch.matmul(L, bm_paths)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths_corr)
    AT1 = (T / N) * torch.sum(St[:, 0, :], dim=-1)
    AT2 = (T / N) * torch.sum(St[:, 1, :], dim=-1)
    if i == 0: ratio = AT1 / AT2
    elif i == 1: ratio = AT2 / AT1
    payoff = torch.clamp(K - ratio, min=0.0)
    return payoff
