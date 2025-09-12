import torch
import numpy as np
from tqdm import tqdm
from WienerChaosExpansion import WienerChaos
import pickle
import os
import time
import copy

from torch.cuda.amp import GradScaler          # FP16 scaler (not needed for bf16)
import torch                                    # use torch.autocast

use_bf16 = torch.cuda.is_bf16_supported()   # A10 -> True
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = None if use_bf16 else GradScaler()

from NeuralNetworks import MultilevelNet, MLP_Operator, ZFromY

def _sd_cpu(module):
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}

class NumericalBSDE:
    def __init__(self, P, pi_M, pi_euler, pi_xi, d, f_BSDE, d_min, d_max, device, path, method = "DBDP1", MultiLevel = True):
        """
        P: truncation of the chaos expansion
        pi_M: list with the points at which we are considering the truncation of the L2([0,T], R^d) basis. 
        pi: list with the grid at which we want to peform ethe Euler scheme. It needs to be a sublist of pi_M
        pi_xi: list with the grid at which we want to evaluate the BM in the terminal condition. It needs to be a sublist of pi_M
        d: dimension of the Brownian motion
        T: time horizon
        f_BSDE: vector field of the BSDE. It needs to be a python function that takes as input (t,y,z,Bm), where
                t is a float, y is a tensor of size (N), z is a tensor of size (N, d) and Bm is a tensor of size (N, d). It returns a tensor of    size (N).
                N is the number of samples that we use when calling the function.
        d_min: array with the minimum achieved by every coefficient of the chaos
        d_max: array with the maximum achieved by every coefficient of the chaos
        """
        self.P, self.pi_M, self.d, self.T, self.pi_euler, self.f_BSDE, self.pi_xi = P, pi_M, d, pi_euler[-1], pi_euler, f_BSDE, pi_xi
        self.wienerchaos = WienerChaos(P, pi_M, pi_xi, d, self.T, device)
        self.method = method

        # Array with the scaling factor when simulating the chaos coeffs using a uniform distribution
        self.d_scaling_a = ((d_max-d_min)/2).float().to(device)
        self.d_scaling_b = ((d_max+d_min)/2).float().to(device)
        #unif = unif_sd * d_scaling_a + d_scaling_b

        # Compute the number of coefficients in the chaos expansion
        self.n_chaos = len(self.wienerchaos.Lambda)
        self.index_m = {}

        self.mean_nets, self.std_nets = {}, {}

        # dim_X is a dictionary such that dim_X[k] indicates the dimension of the forward process X at t_k, if we take out the constant
        # redundant terms
        self.dim_X = {}

        self.config_Y = {}
        self.config_Z = {}
        self.device = device

        self.summary_training = {
            "loss_Euler_history": torch.zeros((len(pi_euler)-1), dtype=torch.float32, device=device),
            "time": torch.zeros((len(pi_euler)-1), dtype=torch.float32, device='cpu'),
            "n_steps": torch.zeros((len(pi_euler)-1), dtype=torch.float32, device='cpu')
        }

        self.path = path
        os.makedirs(path, exist_ok=True)

        if MultiLevel:
            self.model = MultilevelNet
        else:
            self.model = MLP_Operator

        
    def set_tk(self, k):
        """
        This function sets up all the necessary parameters before beggining to train the networks for the step tk.
        """
        self.k = k
        self.tk, self.tk_1 = self.pi_euler[k], self.pi_euler[k+1]
        self.Delta_tk = self.pi_euler[k+1] - self.pi_euler[k]
        self.wienerchaos.set_tm([self.tk, self.tk_1])
        self.index_m[k] = self.wienerchaos.index_m[0]
          
        if k>0:
            self.dim_X[k] = len(self.wienerchaos.index_m[0])

            self.mean_nets[k] = torch.zeros((self.dim_X[k] + self.n_chaos), device=self.device)
            self.mean_nets[k][-self.n_chaos:] = self.d_scaling_b
            
            self.std_nets[k] = torch.zeros((self.dim_X[k] + self.n_chaos), device=self.device)
            self.std_nets[k][:self.dim_X[k]] = 1/torch.sqrt(self.wienerchaos.Lambda_fact_prod[self.index_m[k]])
            self.std_nets[k][-self.n_chaos:] = np.sqrt(1/3) * self.d_scaling_a
            
        elif k == 0:
            self.dim_X[k] = 0
            self.mean_nets[k] = self.d_scaling_b.to(self.device)
            self.std_nets[k] = np.sqrt(1/3) * self.d_scaling_a.to(self.device)

        

    def generate_chaos_coeffs(self, N):
        unif = torch.empty((N, self.n_chaos), device=self.device, dtype=torch.float32).uniform_(-1,1)*self.d_scaling_a + self.d_scaling_b
        return unif 

    def initialize_ZNN_tk(self, config_Z_tk = None):
        """
        This function initializes the network for Z in step t_k.

        config: dictionary with factor, norm_layer, activation, levels, lr, weight_decay, steps_lr_scheduler, gamma_lr_scheduler
        """
        self.config_Z[self.k] = config_Z_tk

        if not config_Z_tk["normalize_input"]:
            mean_nets_Z, std_nets_Z = None, None
        else:
            mean_nets_Z, std_nets_Z = self.mean_nets[self.k], self.std_nets[self.k]

        if self.method == "DBDP1":
            self.Z_NN_tk = self.model(self.dim_X[self.k] + self.n_chaos, self.d, config_Z_tk, mean_nets_Z, std_nets_Z).to(self.device)
            n_params = "{:,}".format(sum(p.numel() for p in self.Z_NN_tk.parameters()))
            print(f"Number of parameters Z_t{self.k}: {n_params}")
        elif self.method == "DBDP2":
            self.Z_NN_tk = ZFromY(self, k=self.k).to(self.device)       
    
    def initialize_YNN_tk(self, config_Y_tk):
        """
        This function initializes the network for Y in step t_k.

        config: dictionary with factor, norm_layer, activation, levels, lr, weight_decay, steps_lr_scheduler, gamma_lr_scheduler
        """
        self.config_Y[self.k] = config_Y_tk
        if not config_Y_tk["normalize_input"]:
            mean_nets_Y, std_nets_Y = None, None
        else:
            mean_nets_Y, std_nets_Y = self.mean_nets[self.k], self.std_nets[self.k]

        self.Y_NN_tk = self.model(self.dim_X[self.k] + self.n_chaos, 1, config_Y_tk, mean_nets_Y, std_nets_Y).to(self.device)

        n_params = "{:,}".format(sum(p.numel() for p in self.Y_NN_tk.parameters()))
        print(f"Number of parameters Y_t{self.k}: {n_params}")
        

    def load_ZNN_tk(self):
        """
        This function loads the network's parameters for Z in step t_k, necessary for the training of YNN_tk
        """
        if self.method == "DBDP1":
            path_config_Z = os.path.join(self.path, 'Hyperparameters', 'config_Z.pickle')
            path_params_Z = os.path.join(self.path, 'Parameters', f"Z_NN_t_{self.k}.pth")
            # We load the dictionary with the hyperparameters
            with open(path_config_Z, 'rb') as f1:
                config_Z = pickle.load(f1)         
            config_Z_tk = config_Z[self.k]
            if not config_Z_tk["normalize_input"]:
                mean_nets_Z, std_nets_Z = None, None
            else:
                mean_nets_Z, std_nets_Z = self.mean_nets[self.k], self.std_nets[self.k]
                
            self.Z_NN_tk = self.model(self.dim_X[self.k] + self.n_chaos, self.d, config_Z_tk, mean_nets_Z, std_nets_Z).to(self.device)
            self.Z_NN_tk.load_state_dict(torch.load(path_params_Z, map_location=self.device))
            
        elif self.method == "DBDP2":
            self.Z_NN_tk = ZFromY(self, k=self.k).to(self.device)

    def load_YNN_tk(self):
        """
        This function loads the network's parameters for Y in step t_k
        """
        path_config_Y = os.path.join(self.path, 'Hyperparameters', 'config_Y.pickle')
        path_params_Y = os.path.join(self.path, 'Parameters', f"Y_NN_t_{self.k}.pth")
        
        if self.tk == self.pi_euler[-1]:
            self.Y_NN_tk = None
        else:
            # We load the dictionary with the hyperparameters
            with open(path_config_Y, 'rb') as f1:
                config_Y = pickle.load(f1)
                
            config_Y_tk = config_Y[self.k]

            if not config_Y_tk["normalize_input"]:
                mean_nets_Y, std_nets_Y = None, None
            else:
                mean_nets_Y, std_nets_Y = self.mean_nets[self.k], self.std_nets[self.k]

            self.Y_NN_tk = self.model(self.dim_X[self.k] + self.n_chaos, 1, config_Y_tk, mean_nets_Y, std_nets_Y).to(self.device)
                
            self.Y_NN_tk.load_state_dict(torch.load(path_params_Y, map_location=self.device))
            

    def load_YNN_tk_1(self):
        """
        This function loads the network's parameters for Y in step t_k+1, necessary for the training of Z_tk
        """
        path_config_Y = os.path.join(self.path, 'Hyperparameters', 'config_Y.pickle')
        path_params_Y = os.path.join(self.path, 'Parameters', f"Y_NN_t_{self.k+1}.pth")
        
        if self.tk == self.pi_euler[-2]:
            self.Y_NN_tk_1 = None
        else:
            # We load the dictionary with the hyperparameters
            with open(path_config_Y, 'rb') as f1:
                config_Y = pickle.load(f1)
                
            config_Y_tk_1 = config_Y[self.k+1]

            if not config_Y_tk_1["normalize_input"]:
                mean_nets_Y, std_nets_Y = None, None
            else:
                mean_nets_Y, std_nets_Y = self.mean_nets[self.k+1], self.std_nets[self.k+1]
                
            self.Y_NN_tk_1 = self.model(self.dim_X[self.k+1] + self.n_chaos, 1, config_Y_tk_1, 
                                                                                mean_nets_Y, std_nets_Y).to(self.device)
            self.Y_NN_tk_1.load_state_dict(torch.load(path_params_Y, map_location=self.device))


    def save_ZNN_tk(self):
        if self.method == "DBDP1":
            path_config_Z = os.path.join(self.path, 'Hyperparameters')
            path_config_Z_pkl = os.path.join(path_config_Z, 'config_Z.pickle')
            os.makedirs(path_config_Z, exist_ok=True)
    
            # Load the existing list if the file exists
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
        path_config_Y = os.path.join(self.path, 'Hyperparameters')
        path_config_Y_pkl = os.path.join(path_config_Y, 'config_Y.pickle')
        os.makedirs(path_config_Y, exist_ok=True)

        # Load the existing list if the file exists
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
        This function samples X_tk, X_tk_1 and DeltaBm_tk := Bm_tk_1-Bm_tk, which are necessary to train the networks for 
        Y_tk and Z_tk.
        """
        X, DeltaBm_tk = self.wienerchaos.sample_X_tm(N, [self.pi_euler[self.k], self.pi_euler[self.k+1]], self.wienerchaos.Lambda_idx_m)
        X_tk, X_tk_1 = X[0], X[1]
        
        return X_tk, X_tk_1, DeltaBm_tk

    def sample_for_training(self, N, explicit = False):
        """
        This function samples f_tk, Y_tk_1, Y_tk, necessary for the training of the network of Y_tk
        Euler: if True, we intend to track down gradients for Z, if False, we don't
        """

        X_tk, X_tk_1, DeltaBm_tk = self.sample_X_tk(N) 
    
        chaos_coeffs = self.generate_chaos_coeffs(N)

    
        with torch.no_grad():
            if self.tk == self.pi_euler[-2]:
                Y_tk_1 = torch.sum(chaos_coeffs * X_tk_1, dim=1).unsqueeze(1)
            else:
                input_net_tk_1 = torch.cat((X_tk_1, chaos_coeffs), dim=1)
                Y_tk_1 = self.Y_NN_tk_1(input_net_tk_1)
                
        if self.k > 0:
            input_net_tk = torch.cat((X_tk, chaos_coeffs), dim=1)
            Z_tk = self.Z_NN_tk(input_net_tk)
            Y_tk = self.Y_NN_tk(input_net_tk) 
        else:
            Z_tk = self.Z_NN_tk(chaos_coeffs)
            Y_tk = self.Y_NN_tk(chaos_coeffs)
            
        # We are using the explicit scheme
        if explicit:
            f_tk = self.f_BSDE(self.tk, Y_tk_1, Z_tk)
        else:
            f_tk = self.f_BSDE(self.tk, Y_tk, Z_tk)

        return Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk.view(N, -1), chaos_coeffs


    def train(self, config_train, explicit = False):
        self.Y_NN_tk = torch.compile(self.Y_NN_tk)
        
        if self.method == "DBDP1":
            self.Z_NN_tk = torch.compile(self.Z_NN_tk)
            params = list(self.Y_NN_tk.parameters()) + list(self.Z_NN_tk.parameters())
        elif self.method == "DBDP2":
            params = list(self.Y_NN_tk.parameters())
            
        optimizer   = torch.optim.AdamW(
                                        params,
                                        lr=config_train["lr"],
                                        weight_decay=config_train["weight_decay"],
                                        betas=(0.9, 0.95),
                                        fused=True  # if torch>=2.0 CUDA build
                                    )
        
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 
                                                              step_size=config_train["steps_lr_scheduler"], # Every X steps we updte the lr
                                                              gamma=config_train["gamma_lr_scheduler"]      # Every X steps we multiply the lr by gamma
                                                             )
        trange = tqdm(range(config_train["n_steps"]), bar_format="{l_bar}{bar:10}{r_bar}")
        start_time = time.time()

        bad_epochs = 0
        best_loss = np.inf
        
        Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk, _ = self.sample_for_training(config_train["batch_size"], explicit)
        loss = self.loss_Euler_tk(Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk)
        
        for step in trange:
                
            if ((step+1) % config_train["n_steps_eval"] == 0) or step == 0:

                self.Y_NN_tk.eval()
                if self.method == "DBDP1":
                    self.Z_NN_tk.eval()
                grad_ctx = torch.no_grad if self.method == "DBDP1" else torch.enable_grad
                with grad_ctx(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=config_train["use_bf16"]):
                    Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk, _ = self.sample_for_training(config_train["batch_size_test"], explicit)
                    
                loss_test = self.loss_Euler_tk(Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk).float()
                if loss_test < best_loss - config_train["epsilon_patience"]:
                    best_params_Y = _sd_cpu(getattr(self.Y_NN_tk, "_orig_mod", self.Y_NN_tk))
                    if self.method == "DBDP1": 
                        best_params_Z = _sd_cpu(getattr(self.Z_NN_tk, "_orig_mod", self.Z_NN_tk))
                    best_loss = loss_test
                    bad_epochs = 0
                else:
                    bad_epochs += 1 
                
                loss = format(loss.item(), ".4e")
                loss_test = format(loss_test.item(), ".4e")

                current_lr = optimizer.param_groups[0]['lr']
                tqdm.write(f'Step [{step}/{config_train["n_steps"]}] of Euler t_{self.k}, LR: {current_lr:.2e}, Training Loss: {loss}, Validation Loss: {loss_test}')    
            
                if bad_epochs == config_train["patience"]: 
                    break

                # back to training
                self.Y_NN_tk.train()
                if self.method == "DBDP1":
                    self.Z_NN_tk.train()

            # training step
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled = config_train["use_bf16"]):
                Z_tk, Y_tk, Y_tk_1, f_tk, DeltaBm_tk, _ = self.sample_for_training(config_train["batch_size"], explicit)
                loss = self.loss_Euler_tk(Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk).float()

            loss.backward()
            optimizer.step()
        
            for g in optimizer.param_groups:
                g['lr'] = max(g['lr'], config_train["lr_min"])
            scheduler.step()
                
        #self.summary_training["loss_Euler_history"][self.k] = best_loss.item()
        if self.method == "DBDP1":
            self.Z_NN_tk = self.Z_NN_tk._orig_mod
            self.Z_NN_tk.load_state_dict(best_params_Z)
        
        self.Y_NN_tk = self.Y_NN_tk._orig_mod
        self.Y_NN_tk.load_state_dict(best_params_Y)
        
        end_time = time.time()
        self.summary_training["time"][self.k] = (end_time - start_time)/60
        self.summary_training["n_steps"][self.k] = step


        with open(os.path.join(self.path, 'summary_training.pkl'), 'wb') as f:
            pickle.dump(self.summary_training, f)


    def loss_Euler_tk(self, Y_tk, Z_tk, Y_tk_1, DeltaBm_tk, f_tk):
        # Inner product Z_tk · ΔB_tk
        zb = (Z_tk * DeltaBm_tk).sum(dim=1, keepdim=True)

        # Residual
        res = Y_tk - Y_tk_1 - self.Delta_tk * f_tk + zb
        return (res ** 2).mean()

    def check_error_Euler_tk(self, N, Ns, use_bf16 = False):
        """
        This function checks the error in the approximation of Y and Z by computing 
        E|Y_tk - Y_tk+1 - hf(tk, Y_tk+1, Z_tk) + Z_tk (B_tk+1 - B_tk)|^2
        """
        self.Y_NN_tk.eval()
        if self.method == "DBDP1":
            self.Z_NN_tk.eval()
        errors = torch.zeros((Ns), device=self.device)

        for n in range(Ns):
            grad_ctx = torch.no_grad if self.method == "DBDP1" else torch.enable_grad
            with grad_ctx(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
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




