import torch

### Vanilla options ###

def call(bm_paths, K, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)      
    # payoff at T
    payoff = torch.relu(St[:, 0, -1] - K)
    return payoff 

def put(bm_paths, K, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)      
    # payoff at T
    payoff = torch.relu(K - St[:, 0, -1])
    return payoff 

### Knock-out options ###

# Down-and-out call
def down_and_out_call(bm_paths, K, L, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MIN over time is above L
    min_vals = St.min(dim=-1).values.squeeze(1)                
    alive = (min_vals > L).float()        
    # payoff at T
    payoff = torch.relu(St[:, 0, -1] - K)
    return alive * payoff 

def up_and_out_call(bm_paths, K, U, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MAX over time is below L
    max_vals = St.max(dim=-1).values.squeeze(1)                
    alive = (max_vals < U).float()        
    # payoff at T
    payoff = torch.relu(St[:, 0, -1]-K)
    return alive * payoff 

def down_and_out_put(bm_paths, K, L, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MIN over time is above L
    min_vals = St.min(dim=-1).values.squeeze(1)                
    alive = (min_vals > L).float()        
    # payoff at T
    payoff = torch.relu(K - St[:, 0, -1])
    return alive * payoff 

def up_and_out_put(bm_paths, K, U, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MAX over time is below L
    max_vals = St.max(dim=-1).values.squeeze(1)                
    alive = (max_vals < U).float()        
    # payoff at T
    payoff = torch.relu(K - St[:, 0, -1])
    return alive * payoff 

### Knock-in options

def down_and_in_call(bm_paths, K, L, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MIN over time is below L
    min_vals = St.min(dim=-1).values.squeeze(1)                
    alive = (min_vals <= L).float()        
    # payoff at T
    payoff = torch.relu(St[:, 0, -1] - K)
    return alive * payoff 

def up_and_in_call(bm_paths, K, U, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MAX over time is above L
    max_vals = St.max(dim=-1).values.squeeze(1)                
    alive = (max_vals >= U).float()        
    # payoff at T
    payoff = torch.relu(St[:, 0, -1]-K)
    return alive * payoff 

def down_and_in_put(bm_paths, K, L, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MIN over time is below L
    min_vals = St.min(dim=-1).values.squeeze(1)                
    alive = (min_vals <= L).float()        
    # payoff at T
    payoff = torch.relu(K - St[:, 0, -1])
    return alive * payoff 

def up_and_in_put(bm_paths, K, U, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MAX over time is above L
    max_vals = St.max(dim=-1).values.squeeze(1)                
    alive = (max_vals >= U).float()        
    # payoff at T
    payoff = torch.relu(K - St[:, 0, -1])
    return alive * payoff 

### Double Knock-out Options

def double_knock_out_call(bm_paths, K, L, U, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MIN over time is above L, ...
    min_vals = St.min(dim=-1).values.squeeze(1)                
    alive_1 = (min_vals > L).float()   
    # ... and if the MAX over time is below U
    max_vals = St.max(dim=-1).values.squeeze(1)                
    alive_2 = (max_vals < U).float()
    # payoff at T
    payoff = torch.relu(St[:, 0, -1] - K)
    return alive_1 * alive_2 * payoff 

def double_knock_out_put(bm_paths, K, L, U, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if the MIN over time is above L, ...
    min_vals = St.min(dim=-1).values.squeeze(1)                
    alive_1 = (min_vals > L).float()   
    # ... and if the MAX over time is below U
    max_vals = St.max(dim=-1).values.squeeze(1)                
    alive_2 = (max_vals < U).float()
    # payoff at T
    payoff = torch.relu(K - St[:, 0, -1])
    return alive_1 * alive_2 * payoff 

### Double Knock-In options

def double_knock_in_call(bm_paths, K, L, U, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if either the MIN over time is below L, ...
    min_vals = St.min(dim=-1).values.squeeze(1)                
    alive_1 = (min_vals <= L).float()   
    # ... or if the MAX over time is above U
    max_vals = St.max(dim=-1).values.squeeze(1)                
    alive_2 = (max_vals >= U).float()
    # payoff at T
    payoff = torch.relu(St[:, 0, -1] - K)
    alive = torch.maximum(alive_1, alive_2)
    return alive * payoff 

def double_knock_in_put(bm_paths, K, L, U, mu = 0.05, sigma = 0.2, S0 = 1, T = 1): 
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    # barrier survives if either the MIN over time is below L, ...
    min_vals = St.min(dim=-1).values.squeeze(1)                
    alive_1 = (min_vals <= L).float()   
    # ... or if the MAX over time is above U
    max_vals = St.max(dim=-1).values.squeeze(1)                
    alive_2 = (max_vals >= U).float()
    # payoff at T
    payoff = torch.relu(K - St[:, 0, -1])
    alive = torch.maximum(alive_1, alive_2)
    return alive * payoff 


### Fixed strike power-Asian options

def power_Asian_call_fixed_strike(bm_paths, K, p, mu=0.05, sigma=0.2, S0=1.0, T=1.0):
    # bm_paths: (N, 1, M+1), with W_0 = 0 at index 0
    M = bm_paths.shape[-1] - 1
    t = torch.linspace(0.0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths)  # (N,1,M+1)
    AT = St[:, 0, 1:].mean(dim=-1)  # exclude t0
    payoff = torch.relu(AT.pow(p) - K)
    return payoff

def power_Asian_put_fixed_strike(bm_paths, K, p, mu=0.05, sigma=0.2, S0=1.0, T=1.0):
    M = bm_paths.shape[-1] - 1
    t = torch.linspace(0.0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    St = S0 * torch.exp((mu - 0.5 * sigma**2) * t + sigma * bm_paths)
    AT = St[:, 0, 1:].mean(dim=-1)  # exclude t0
    payoff = torch.relu(K - AT.pow(p))
    return payoff


### Floating-strike power-Asian options

def power_Asian_call_floating_strike(bm_paths, p, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths) 
    # Compute average
    AT = St[:, 0, 1:].mean(dim=-1)  
    # payoff at T
    payoff = torch.relu(St[:, 0, -1] - AT.pow(p))
    return payoff 

def power_Asian_put_floating_strike(bm_paths, p, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths) 
    # Compute average
    AT = St[:, 0, 1:].mean(dim=-1)  
    # payoff at T
    payoff = torch.relu(AT.pow(p) - St[:, 0, -1])
    return payoff 


### Fixed Strike Lookbacks

def lookback_fixed_strike_call(bm_paths, K, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    max_vals = St[:, 0, 1:].max(dim=-1).values               
    # payoff at T
    payoff = torch.relu(max_vals - K)
    return payoff

def lookback_fixed_strike_put(bm_paths, K, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    min_vals = St[:, 0, 1:].min(dim=-1).values                   
    # payoff at T
    payoff = torch.relu(K - min_vals)
    return payoff

### Floating Strike Lookbacks

def power_lookback_floating_strike_call(bm_paths, p, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M =bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    min_vals = St[:, 0, 1:].min(dim=-1).values                    
    # payoff at T
    payoff = torch.relu(St[:, 0, -1] - min_vals.pow(p))
    return payoff

def power_lookback_floating_strike_put(bm_paths, p, mu = 0.05, sigma = 0.2, S0 = 1, T = 1):
    M = bm_paths.shape[-1]-1
    # time grid
    t = torch.linspace(0, T, M+1, device=bm_paths.device, dtype=bm_paths.dtype)
    # simulate stock paths under Q: log S_t = log S0 + (r-σ²/2)t + σ·W_t
    St = S0 * torch.exp((mu - 0.5*sigma**2) * t + sigma * bm_paths)
    max_vals = St[:, 0, 1:].max(dim=-1).values                   
    # payoff at T
    payoff = torch.relu(max_vals.pow(p) - St[:, 0, -1])
    return payoff