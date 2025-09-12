import torch
import numpy as np
from tqdm import tqdm
from WienerChaosExpansion import WienerChaos
import pickle
import os
import time                                   
  
amp_dtype = torch.bfloat16 

from NeuralNetworks import MultilevelNet, MLP_Operator, LateFusionModel, LateFusionMultilevelNet 

def _sd_cpu(module):
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}

import torch
import numpy as np
from tqdm import tqdm
from WienerChaosExpansion import WienerChaos
import pickle
import os
import time                                   
  
amp_dtype = torch.bfloat16 

from NeuralNetworks import MultilevelNet, MLP_Operator, LateFusionModel, LateFusionMultilevelNet 

def _sd_cpu(module):
    # stash state_dict on CPU to avoid CUDA context issues when saving best params
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}

class NumericalBSDE:
    def __init__(self, P, pi_M, pi_euler, pi_xi, d, f_BSDE, d_min, d_max, device, path, late_fusion = False, MultiLevel = True):
        """
        P: chaos truncation order
        pi_M: grid for truncating the L^2([0,T]; R^d) basis (also used by Wiener chaos)
        pi_euler: Euler grid (must be subset of pi_M)
        pi_xi: grid used inside the terminal condition (must be subset of pi_M)
        d: Brownian dimension
        f_BSDE: driver g(t, y, z) -> (N,1) given t scalar, y (N,1), z (N,d)
        d_min, d_max: elementwise bounds for chaos coefficients used to sample K
        """
        self.P, self.pi_M, self.d, self.T, self.pi_euler, self.f_BSDE, self.pi_xi = P, pi_M, d, pi_euler[-1], pi_euler, f_BSDE, pi_xi
        self.wienerchaos = WienerChaos(P, pi_M, pi_xi, d, self.T, device)
        self.late_fusion = late_fusion

        # affine map from U(-1,1) to [d_min, d_max] for each chaos coeff
        self.d_scaling_a = ((d_max - d_min) / 2).float().to(device)
        self.d_scaling_b = ((d_max + d_min) / 2).float().to(device)

        # number of chaos coefficients in the truncated basis
        self.n_chaos = len(self.wienerchaos.Lambda)
        self.index_m = {}  # cache index set at each step (for X_tk dims)

        # input normalization stats per step (concat(X_tk, d_a))
        self.mean_nets, self.std_nets = {}, {}

        # effective dim of X_tk (excl constant redundancies); filled in set_tk
        self.dim_X = {}

        self.config_Y = {}
        self.config_Z = {}
        self.device = device

        # light training log per Euler step (filled in train/check_error)
        self.summary_training = {
            "loss_Euler_history": torch.zeros((len(pi_euler)-1), dtype=torch.float32, device=device),
            "time": torch.zeros((len(pi_euler)-1), dtype=torch.float32, device='cpu'),
            "n_steps": torch.zeros((len(pi_euler)-1), dtype=torch.float32, device='cpu')
        }

        self.path = path
        os.makedirs(path, exist_ok=True)

        # pick the model class once; actual nets are instantiated per step
        if late_fusion:
            self.model = LateFusionMultilevelNet if MultiLevel else LateFusionModel
        else:
            self.model = MultilevelNet if MultiLevel else MLP_Operator 

    def set_tk(self, k):
        """
        Prepare step k: cache time bounds, set chaos indices, and set up
        per-step input normalization for nets at t_k.
        """
        self.k = k
        self.tk, self.tk_1 = self.pi_euler[k], self.pi_euler[k+1]
        self.Delta_tk = self.pi_euler[k+1] - self.pi_euler[k]
        self.wienerchaos.set_tm([self.tk, self.tk_1])
        self.index_m[k] = self.wienerchaos.index_m[0]
          
        if k > 0:
            # dim of forward features X_{t_k} used by nets
            self.dim_X[k] = len(self.wienerchaos.index_m[0])

            # mean: zeros for X-part, midpoint for chaos coeffs
            self.mean_nets[k] = torch.zeros((self.dim_X[k] + self.n_chaos), device=self.device)
            self.mean_nets[k][-self.n_chaos:] = self.d_scaling_b
            
            # std: 1/sqrt(var) for X-part (from chaos basis), sqrt(1/3)*scale for U(-1,1) mapped chaos coeffs
            self.std_nets[k] = torch.zeros((self.dim_X[k] + self.n_chaos), device=self.device)
            self.std_nets[k][:self.dim_X[k]] = 1/torch.sqrt(self.wienerchaos.Lambda_fact_prod[self.index_m[k]])
            self.std_nets[k][-self.n_chaos:] = np.sqrt(1/3) * self.d_scaling_a
            
        elif k == 0:
            # at t0 there’s no X input
            self.dim_X[k] = 0
            self.mean_nets[k] = self.d_scaling_b.to(self.device)
            self.std_nets[k] = np.sqrt(1/3) * self.d_scaling_a.to(self.device)

    def generate_chaos_coeffs(self, N):
        # sample chaos coeffs uniformly in the hyper-rectangle ∏_a [d_min(a), d_max(a)]
        unif = torch.empty((N, self.n_chaos), device=self.device, dtype=torch.float32).uniform_(-1, 1)
        return unif * self.d_scaling_a + self.d_scaling_b

    def initialize_ZNN_tk(self, config_Z_tk = None):
        """
        Instantiate Z-network for step t_k with optional input normalization.
        """
        self.config_Z[self.k] = config_Z_tk

        if not config_Z_tk["normalize_input"]:
            mean_nets_Z, std_nets_Z = None, None
        else:
            mean_nets_Z, std_nets_Z = self.mean_nets[self.k], self.std_nets[self.k]

        in_dim = self.dim_X[self.k] + self.n_chaos
        if self.late_fusion:
            self.Z_NN_tk = self.model(in_dim, self.d, config_Z_tk, mean_nets_Z, std_nets_Z,
                                      chaos_dim=self.n_chaos, x_dim=self.dim_X[self.k]).to(self.device)
        else:
            self.Z_NN_tk = self.model(in_dim, self.d, config_Z_tk, mean_nets_Z, std_nets_Z).to(self.device)

        n_params = "{:,}".format(sum(p.numel() for p in self.Z_NN_tk.parameters()))
        print(f"Number of parameters Z_t{self.k}: {n_params}")  
    
    def initialize_YNN_tk(self, config_Y_tk):
        """
        Instantiate Y-network for step t_k with optional input normalization.
        """
        self.config_Y[self.k] = config_Y_tk
        if not config_Y_tk["normalize_input"]:
            mean_nets_Y, std_nets_Y = None, None
        else:
            mean_nets_Y, std_nets_Y = self.mean_nets[self.k], self.std_nets[self.k]

        in_dim = self.dim_X[self.k] + self.n_chaos
        if self.late_fusion:
            self.Y_NN_tk = self.model(in_dim, 1, config_Y_tk, mean_nets_Y, std_nets_Y,
                                      chaos_dim=self.n_chaos, x_dim=self.dim_X[self.k]).to(self.device)
        else:
            self.Y_NN_tk = self.model(in_dim, 1, config_Y_tk, mean_nets_Y, std_nets_Y).to(self.device)

        n_params = "{:,}".format(sum(p.numel() for p in self.Y_NN_tk.parameters()))
        print(f"Number of parameters Y_t{self.k}: {n_params}")
        

    def load_ZNN_tk(self):
        """
        Load Z-network for step t_k from disk (hyperparams + weights).
        """
        path_config_Z = os.path.join(self.path, 'Hyperparameters', 'config_Z.pickle')
        path_params_Z = os.path.join(self.path, 'Parameters', f"Z_NN_t_{self.k}.pth")

        with open(path_config_Z, 'rb') as f1:
            config_Z = pickle.load(f1)
        config_Z_tk = config_Z[self.k]

        if not config_Z_tk["normalize_input"]:
            mean_nets_Z, std_nets_Z = None, None
        else:
            mean_nets_Z, std_nets_Z = self.mean_nets[self.k], self.std_nets[self.k]

        in_dim = self.dim_X[self.k] + self.n_chaos
        if self.late_fusion:
            self.Z_NN_tk = self.model(in_dim, self.d, config_Z_tk, mean_nets_Z, std_nets_Z,
                                      chaos_dim=self.n_chaos, x_dim=self.dim_X[self.k]).to(self.device)  
        else:
            self.Z_NN_tk = self.model(in_dim, self.d, config_Z_tk, mean_nets_Z, std_nets_Z).to(self.device)

        self.Z_NN_tk.load_state_dict(torch.load(path_params_Z, map_location=self.device))
            

    def load_YNN_tk(self):
        """
        Load Y-network for step t_k from disk (hyperparams + weights).
        """
        path_config_Y = os.path.join(self.path, 'Hyperparameters', 'config_Y.pickle')
        path_params_Y = os.path.join(self.path, 'Parameters', f"Y_NN_t_{self.k}.pth")
        
        if self.tk == self.pi_euler[-1]:
            # last timepoint has no Y net to train/use
            self.Y_NN_tk = None
        else:
            with open(path_config_Y, 'rb') as f1:
                config_Y = pickle.load(f1)
            config_Y_tk = config_Y[self.k]

            if not config_Y_tk["normalize_input"]:
                mean_nets_Y, std_nets_Y = None, None
            else:
                mean_nets_Y, std_nets_Y = self.mean_nets[self.k], self.std_nets[self.k]
            
            in_dim = self.dim_X[self.k] + self.n_chaos
            if self.late_fusion:
                self.Y_NN_tk = self.model(in_dim, 1, config_Y_tk, mean_nets_Y, std_nets_Y,
                                          chaos_dim=self.n_chaos, x_dim=self.dim_X[self.k]).to(self.device)
            else:
                self.Y_NN_tk = self.model(in_dim, 1, config_Y_tk, mean_nets_Y, std_nets_Y).to(self.device)
                
            self.Y_NN_tk.load_state_dict(torch.load(path_params_Y, map_location=self.device))
            

    def load_YNN_tk_1(self):
        """
        Load Y-network for step t_{k+1} (needed to train Z at step k).
        """
        path_config_Y = os.path.join(self.path, 'Hyperparameters', 'config_Y.pickle')
        path_params_Y = os.path.join(self.path, 'Parameters', f"Y_NN_t_{self.k+1}.pth")
        
        if self.tk == self.pi_euler[-2]:
            self.Y_NN_tk_1 = None
        else:
            with open(path_config_Y, 'rb') as f1:
                config_Y = pickle.load(f1)
            config_Y_tk_1 = config_Y[self.k+1]

            if not config_Y_tk_1["normalize_input"]:
                mean_nets_Y, std_nets_Y = None, None
            else:
                mean_nets_Y, std_nets_Y = self.mean_nets[self.k+1], self.std_nets[self.k+1]
                
            in_dim = self.dim_X[self.k+1] + self.n_chaos
            if self.late_fusion:
                self.Y_NN_tk_1 = self.model(in_dim, 1, config_Y_tk_1, mean_nets_Y, std_nets_Y,
                                            chaos_dim=self.n_chaos, x_dim=self.dim_X[self.k+1]).to(self.device)
            else:
                self.Y_NN_tk_1 = self.model(in_dim, 1, config_Y_tk_1, mean_nets_Y, std_nets_Y).to(self.device)

            self.Y_NN_tk_1.load_state_dict(torch.load(path_params_Y, map_location=self.device))


    def save_ZNN_tk(self):
        # persist Z hyperparams dict (per step) and current weights
        path_config_Z = os.path.join(self.path, 'Hyperparameters')
        path_config_Z_pkl = os.path.join(path_config_Z, 'config_Z.pickle')
        os.makedirs(path_config_Z, exist_ok=True)

        if os.path.exists(path_config_Z_pkl):
            with open(path_config_Z_pkl, 'rb') as f:
                config_Z = pickle.load(f)
            config_Z[self.k] = self.config_Z[self.k]
            self.config_Z = config_Z

        with open(path_config_Z_pkl, 'wb') as f:
            pickle.dump(self.config_Z, f)
        
        path_params_Z = os.path.join(self.path, 'Parameters')
        path_params_Z_pth = os.path.join(path_params_Z, f"Z_NN_t_{self.k}.pth")
        os.makedirs(path_params_Z, exist_ok=True)
        torch.save(self.Z_NN_tk.state_dict(), path_params_Z_pth)
        
    def save_YNN_tk(self):
        # persist Y hyperparams dict (per step) and current weights
        path_config_Y = os.path.join(self.path, 'Hyperparameters')
        path_config_Y_pkl = os.path.join(path_config_Y, 'config_Y.pickle')
        os.makedirs(path_config_Y, exist_ok=True)

        if os.path.exists(path_config_Y_pkl):
            with open(path_config_Y_pkl, 'rb') as f:
                config_Y = pickle.load(f)
            config_Y[self.k] = self.config_Y[self.k]
            self.config_Y = config_Y

        with open(path_config_Y_pkl, 'wb') as f:
            pickle.dump(self.config_Y, f)
        
        path_params_Y = os.path.join(self.path, 'Parameters')
        path_params_Y_pth = os.path.join(path_params_Y, f"Y_NN_t_{self.k}.pth")
        os.makedirs(path_params_Y, exist_ok=True)
        torch.save(self.Y_NN_tk.state_dict(), path_params_Y_pth)

    def sample_X_tk(self, N):
        """
        Sample (X_tk, X_tk+1, ΔB_tk) from the truncated chaos SDE.
        Shapes:
          X_tk:   (N, dim_X_k)
          X_tk_1: (N, dim_X_{k+1})
          ΔB_tk:  (N, d)
        """
        X, DeltaBm_tk = self.wienerchaos.sample_X_tm(N, [self.pi_euler[self.k], self.pi_euler[self.k+1]], self.wienerchaos.Lambda_idx_m)
        X_tk, X_tk_1 = X[0], X[1]
        return X_tk, X_tk_1, DeltaBm_tk

    def sample_for_training(self, N, explicit = False):
        """
        One mini-batch:
          • sample X, ΔB
          • sample chaos coeffs d_a ~ U([d_min, d_max])
          • get Y_{k+1} (from NN or terminal projection)
          • evaluate Y_k, Z_k at current θ
          • compute driver f at t_k (explicit or implicit-style)
        """
        X_tk, X_tk_1, DeltaBm_tk = self.sample_X_tk(N) 
        chaos_coeffs = self.generate_chaos_coeffs(N)

        with torch.no_grad():
            if self.tk == self.pi_euler[-2]:
                # last Euler step: Y_{k+1} is projection on chaos basis
                Y_tk_1 = torch.sum(chaos_coeffs * X_tk_1, dim=1).unsqueeze(1)
            else:
                input_net_tk_1 = torch.cat((X_tk_1, chaos_coeffs), dim=1)
                Y_tk_1 = self.Y_NN_tk_1(input_net_tk_1)
                
        if self.k > 0:
            input_net_tk = torch.cat((X_tk, chaos_coeffs), dim=1)
            Z_tk = self.Z_NN_tk(input_net_tk)
            Y_tk = self.Y_NN_tk(input_net_tk) 
        else:
            # at t0 there is no X input
            Z_tk = self.Z_NN_tk(chaos_coeffs)
            Y_tk = self.Y_NN_tk(chaos_coeffs)
            
        # explicit scheme option toggles whether f uses Y_{k+1} or Y_k
        if explicit:
            f_tk = self.f_BSDE(self.tk, Y_tk_1, Z_tk)
        else:
            f_tk = self.f_BSDE(self.tk, Y_tk, Z_tk)

        return Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk.view(N, -1), chaos_coeffs


    def train(self, config_train, explicit = False):
        # compile can help on PyTorch 2.x; keep references to original in _orig_mod
        self.Y_NN_tk = torch.compile(self.Y_NN_tk)
        self.Z_NN_tk = torch.compile(self.Z_NN_tk)

        params = list(self.Y_NN_tk.parameters()) + list(self.Z_NN_tk.parameters())
        optimizer = torch.optim.AdamW(
            params,
            lr=config_train["lr"],
            weight_decay=config_train["weight_decay"],
            betas=(0.9, 0.95),
            fused=True  # if torch>=2.0 CUDA build
        )
        
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config_train["steps_lr_scheduler"],  # decay every X steps
            gamma=config_train["gamma_lr_scheduler"]
        )

        trange = tqdm(range(config_train["n_steps"]), bar_format="{l_bar}{bar:10}{r_bar}")
        start_time = time.time()

        bad_epochs = 0
        best_loss = np.inf
        
        # warmup batch for initial loss print
        Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk, _ = self.sample_for_training(config_train["batch_size"], explicit)
        loss = self.loss_Euler_tk(Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk)
        
        for step in trange:
            # periodic eval on a large batch (no grad, optional bf16)
            if ((step + 1) % config_train["n_steps_eval"] == 0) or step == 0:
                self.Y_NN_tk.eval()
                self.Z_NN_tk.eval()
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=config_train["use_bf16"]):
                    Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk, _ = self.sample_for_training(config_train["batch_size_test"], explicit)
                loss_test = self.loss_Euler_tk(Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk).float()

                # simple patience on validation loss
                if loss_test < best_loss - config_train["epsilon_patience"]:
                    best_params_Y = _sd_cpu(getattr(self.Y_NN_tk, "_orig_mod", self.Y_NN_tk))
                    best_params_Z = _sd_cpu(getattr(self.Z_NN_tk, "_orig_mod", self.Z_NN_tk))
                    best_loss = loss_test
                    bad_epochs = 0
                else:
                    bad_epochs += 1 
                
                loss_str = format(loss.item(), ".4e")
                loss_test_str = format(loss_test.item(), ".4e")
                current_lr = optimizer.param_groups[0]['lr']
                tqdm.write(f'Step [{step}/{config_train["n_steps"]}] of Euler t_{self.k}, LR: {current_lr:.2e}, Training Loss: {loss_str}, Validation Loss: {loss_test_str}')    
            
                if bad_epochs == config_train["patience"]:
                    # early stop
                    break

                # back to train mode
                self.Y_NN_tk.train()
                self.Z_NN_tk.train()

            # training step
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=config_train["use_bf16"]):
                Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk, _ = self.sample_for_training(config_train["batch_size"], explicit)
                loss = self.loss_Euler_tk(Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk).float()

            loss.backward()
            optimizer.step()
        
            # clamp LR to lr_min and apply scheduler decay
            for g in optimizer.param_groups:
                g['lr'] = max(g['lr'], config_train["lr_min"])
            scheduler.step()
                
        # restore best weights (compiled modules carry _orig_mod)
        self.Z_NN_tk = self.Z_NN_tk._orig_mod
        self.Z_NN_tk.load_state_dict(best_params_Z)
        
        self.Y_NN_tk = self.Y_NN_tk._orig_mod
        self.Y_NN_tk.load_state_dict(best_params_Y)
        
        end_time = time.time()
        self.summary_training["time"][self.k] = (end_time - start_time) / 60  # minutes
        self.summary_training["n_steps"][self.k] = step

        # persist per-step summary (overwrites file each step—intentional)
        with open(os.path.join(self.path, 'summary_training.pkl'), 'wb') as f:
            pickle.dump(self.summary_training, f)


    def loss_Euler_tk(self, Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk):
        """
        Squared Euler residual at step k:
        (Y_k - Y_{k+1} - h f(t_k,·) + Z_k · ΔB_k)^2
        """
        zb = (Z_tk * DeltaBm_tk).sum(dim=1, keepdim=True)
        res = Y_tk - Y_tk_1 - self.Delta_tk * f_tk + zb
        return (res ** 2).mean()

    def check_error_Euler_tk(self, N, Ns, use_bf16 = False):
        """
        Monte Carlo estimate of E[ residual^2 ] at step k using Ns batches.
        """
        self.Y_NN_tk.eval()
        self.Z_NN_tk.eval()
        errors = torch.zeros((Ns), device=self.device)

        for n in range(Ns):
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk, _ = self.sample_for_training(N)
                errors[n] = self.loss_Euler_tk(Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk)

        self.summary_training["loss_Euler_history"][self.k] = torch.mean(errors)
        with open(os.path.join(self.path, 'summary_training.pkl'), 'wb') as f:
            pickle.dump(self.summary_training, f)
        
        error = format(self.summary_training["loss_Euler_history"][self.k].item(), ".4e")
        print(f'Mean Euler Error: {error}')
        return error

    def print_summary_training(self):
        for k in range(len(self.pi_euler)-1):
            print(
                f'Loss at time t_{k} for Euler: {self.summary_training["loss_Euler_history"][k]:.6f}. '
                f'Time: {self.summary_training["time"][k]:.1f} min. '
                f'Steps: {self.summary_training["n_steps"][k]:,}'
            )
