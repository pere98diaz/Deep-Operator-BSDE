import torch
import torch.nn as nn
import math

"""
The MultiLevelNet code is taken from "Numerically Solving Parametric Families of High-Dimensional Kolmogorov Partial Differential Equations via Deep Learning"
https://github.com/juliusberner/deep_kolmogorov
"""

class FP32SafeLayerNorm(nn.LayerNorm):
    """
    LayerNorm that:
      - checks last dim matches normalized_shape
      - does the normalization math in float32, returns to input dtype
    """
    def __init__(self, normalized_shape, eps=1e-4, elementwise_affine=True):
        super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ns = self.normalized_shape
        expected = ns if isinstance(ns, int) else ns[0]
        assert x.shape[-1] == expected, \
            f"LayerNorm expected last dim {expected}, got {x.shape[-1]}"
        y = super().forward(x.float())
        return y.to(x.dtype)

NORMLAYERS = {
    #"layernorm": nn.LayerNorm,
    "layernorm": FP32SafeLayerNorm,
    "batchnorm": nn.BatchNorm1d,
    "none": nn.Identity,
}

ACTIVATION = {
    "ReLU": nn.ReLU(),
    "Tanh": nn.Tanh()
}

EPSILON = 1e-04

class MLP_Operator(nn.Module):
    """
    MLP with input standardization.
    Hidden architecture is defined by:
      - factor: hidden width = factor * in_size
      - depth:  number of hidden layers
    Activation pulled from ACTIVATION registry by name.
    """
    def __init__(self, in_size, out_size, config, mean=None, std=None):
        super().__init__()
        factor = config["factor"]
        depth  = config["levels"]
        act_name = config["activation"]  # e.g. "Tanh" or "ReLU"
        act_type = type(ACTIVATION[act_name])  # instantiate fresh modules

        hidden = math.floor(factor * in_size)  # keep consistent with MultilevelNet

        layers = []
        if depth == 0:
            layers.append(nn.Linear(in_size, out_size))
        else:
            # input -> first hidden
            layers.append(nn.Linear(in_size, hidden))
            layers.append(act_type())
            # hidden blocks
            for _ in range(depth - 1):
                layers.append(nn.Linear(hidden, hidden))
                layers.append(act_type())
            # last hidden -> output
            layers.append(nn.Linear(hidden, out_size))

        self.net = nn.Sequential(*layers)

        # match optimizer grouping pattern
        self.params_groups = [{"params": self.net.parameters()}]

        # mean/std buffers (device-safe + serialized)
        self.register_buffer("input_mean", mean if mean is not None else torch.zeros(in_size))
        self.register_buffer("input_std",  std if std is not None else torch.ones(in_size))

    def forward(self, tensor):

        # standardize like MultilevelNet
        tensor = (tensor - self.input_mean) / self.input_std

        out = self.net(tensor)
        #return torch.unsqueeze(out, dim=-1)
        return out

    

class LevelNet(nn.Module):
    """
    Network module for a single level.
    """

    def __init__(self, in_size, out_size, dim, level, norm_layer, activation):
        super().__init__()
        self.level = level
        self.dense_layers = nn.ModuleList([nn.Linear(in_size, dim, bias=False)])
        self.dense_layers += [
            nn.Linear(dim, dim, bias=False) for _ in range(2 ** level - 1)
        ]
        self.dense_layers.append(nn.Linear(dim, out_size))
        self.norm_layers = nn.ModuleList(
            [NORMLAYERS[norm_layer](dim, eps=EPSILON) for _ in range(2 ** level)]
        )
        self.act = ACTIVATION[activation]

    def forward(self, tensor, res_tensors=None):
        out_tensors = []
        tensor = self.dense_layers[0](tensor)
        for i, dense in enumerate(self.dense_layers[1:]):
            tensor = self.norm_layers[i](tensor)
            tensor = self.act(tensor)
            tensor = dense(tensor)
            if res_tensors:
                tensor = tensor + res_tensors[i]
            if i % 2 or self.level == 0:
                out_tensors.append(tensor)
        return out_tensors


class MultilevelNet(nn.Module):
    """
    Multilevel net with input normalization using precomputed mean and std.
    """
    def __init__(self, in_size, out_size, config, mean=None, std=None):
        super().__init__()
        dim = math.floor(config["factor"] * in_size)
        self.nets = nn.ModuleList(
            [
                LevelNet(in_size, out_size, dim, level, config["norm_layer"], config["activation"])
                for level in range(config["levels"])
            ]
        )
        self.params_groups = [{"params": net.parameters()} for net in self.nets]

        # Store mean and std as buffers for proper device and serialization behavior
        self.register_buffer("input_mean", mean if mean is not None else torch.zeros(in_size))
        self.register_buffer("input_std", std if std is not None else torch.ones(in_size))

    def forward(self, tensor):
        # Standardize input using stored mean and std
        tensor = (tensor - self.input_mean) / self.input_std

        res_tensors = None
        for net in self.nets[::-1]:
            res_tensors = net(tensor, res_tensors)
        #return torch.unsqueeze(res_tensors[-1], dim=-1)
        return res_tensors[-1]
    

import math
import torch
import torch.nn as nn

# Reuse your registries
# ACTIVATION = {"ReLU": nn.ReLU(), "Tanh": nn.Tanh()}
# NORMLAYERS = {"layernorm": FP32SafeLayerNorm, "batchnorm": nn.BatchNorm1d, "none": nn.Identity}

class LateFusionModel(nn.Module):
    """
    Late fusion MLP:
      - Deep trunk on chaos_coeffs (first chaos_dim features)
      - Inject x (last x_dim features) via:
          x_mode = "concat"   -> concat projected x
                 = "residual" -> add f(x) to hidden
                 = "film"     -> h = gamma(x) * h + beta(x)
      - Shallow head after injection
      - (Optional) Sum an additional affine transform of x to the final output:
          output = head(h) + affine_out(x)
    """
    def __init__(self, in_size, out_size, config, mean=None, std=None, *, chaos_dim=None, x_dim=None):
        super().__init__()
        assert chaos_dim is not None and x_dim is not None, "Provide chaos_dim and x_dim."
        assert chaos_dim + x_dim == in_size, f"in_size must equal chaos_dim+x_dim (got {in_size} vs {chaos_dim}+{x_dim})"

        self.chaos_dim, self.x_dim = int(chaos_dim), int(x_dim)
        self.has_x = self.x_dim > 0

        factor    = float(config["factor"])
        levels    = int(config["levels"])
        act_type  = type(ACTIVATION[config["activation"]])
        Norm      = NORMLAYERS.get(config.get("norm_layer", "none"), nn.Identity)

        inject_at   = int(config.get("inject_at", levels))
        x_mode      = config.get("x_mode", "residual")  # "residual" | "concat" | "film"
        x_proj_w    = int(config.get("x_proj", min(64, self.x_dim if self.x_dim > 0 else 1)))
        head_lvls   = int(config.get("head_levels", 1))
        head_fact   = float(config.get("head_factor", 1.0))
        affine_sum  = bool(config.get("affine_sum", False))  # NEW
        assert 1 <= inject_at <= max(levels, 1), "inject_at must be in [1, levels]"

        self.x_mode = x_mode
        self.inject_at = inject_at
        self.affine_sum = affine_sum and self.has_x  # only effective if x is present

        trunk_hidden = max(1, math.floor(factor * self.chaos_dim))

        # ---------- Trunk over chaos_coeffs ----------
        # Blocks: Linear -> Norm -> Act
        self.trunk = nn.ModuleList()
        in_w = self.chaos_dim
        for _ in range(levels):
            self.trunk.append(nn.Sequential(
                nn.Linear(in_w, trunk_hidden, bias=(Norm is nn.Identity)),
                Norm(trunk_hidden),
                act_type(),
            ))
            in_w = trunk_hidden

        # ---------- x adapters & head input dim ----------
        if x_mode == "concat":
            if self.has_x:
                self.x_adapter = nn.Linear(self.x_dim, x_proj_w)
            head_in = trunk_hidden + (x_proj_w if self.has_x else 0)
        elif x_mode == "residual":
            if self.has_x:
                self.x_adapter = nn.Sequential(
                    nn.Linear(self.x_dim, x_proj_w), act_type(),
                    nn.Linear(x_proj_w, trunk_hidden)
                )
            head_in = trunk_hidden
        elif x_mode == "film":
            if self.has_x:
                self.x_gamma = nn.Linear(self.x_dim, trunk_hidden)
                self.x_beta  = nn.Linear(self.x_dim, trunk_hidden)
            head_in = trunk_hidden
        else:
            raise ValueError("config['x_mode'] must be 'concat', 'residual', or 'film'.")

        # ---------- Head after injection ----------
        # For concat the head_in includes x_proj; otherwise it's trunk_hidden
        head_hidden = max(1, math.floor(head_fact * (head_in if x_mode == "concat" else trunk_hidden)))

        head_layers = []
        if head_lvls == 0:
            head_layers.append(nn.Linear(head_in, out_size))
        else:
            head_layers += [nn.Linear(head_in, head_hidden, bias=(Norm is nn.Identity)),
                            Norm(head_hidden),
                            act_type()]
            for _ in range(head_lvls - 1):
                head_layers += [nn.Linear(head_hidden, head_hidden, bias=(Norm is nn.Identity)),
                                Norm(head_hidden),
                                act_type()]
            head_layers += [nn.Linear(head_hidden, out_size)]
        self.head = nn.Sequential(*head_layers)

        # ---------- Optional affine output on x (summed) ----------
        if self.affine_sum:
            self.affine_out = nn.Linear(self.x_dim, out_size, bias=True)

        # ---------- Param groups ----------
        groups = []
        groups.append({"params": [p for m in self.trunk for p in m.parameters()], "name": "trunk"})
        if self.has_x:
            if x_mode in ("concat", "residual"):
                groups.append({"params": self.x_adapter.parameters(), "name": "x_adapter"})
            else:  # film
                groups.append({"params": list(self.x_gamma.parameters()) + list(self.x_beta.parameters()),
                               "name": "x_adapter"})
        groups.append({"params": self.head.parameters(), "name": "head"})
        if self.affine_sum:
            groups.append({"params": self.affine_out.parameters(), "name": "affine_out"})
        self.params_groups = groups

        # ---------- Input standardization (separate) ----------
        if mean is None: mean = torch.zeros(in_size)
        if std  is None: std  = torch.ones(in_size)
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std  = torch.as_tensor(std,  dtype=torch.float32)
        assert mean.numel() == in_size and std.numel() == in_size

        self.register_buffer("input_mean_chaos", mean[:self.chaos_dim].clone())
        self.register_buffer("input_std_chaos",  std[:self.chaos_dim].clone())
        self.register_buffer("input_mean_x",     mean[self.chaos_dim:].clone())
        self.register_buffer("input_std_x",      std[self.chaos_dim:].clone())

    @staticmethod
    def _standardize(x, mean, std):
        return (x - mean) / (std + 1e-8)

    def forward(self, tensor):
        """
        tensor: (N, chaos_dim + x_dim) = concat [chaos_coeffs, x]
        """
        chaos_coeffs = tensor[:, :self.chaos_dim]
        x            = tensor[:, self.chaos_dim:]

        chaos_coeffs = self._standardize(chaos_coeffs, self.input_mean_chaos, self.input_std_chaos)
        if self.has_x:
            x_std = self._standardize(x, self.input_mean_x, self.input_std_x)

        # trunk up to inject_at
        h = chaos_coeffs
        for li in range(len(self.trunk)):
            h = self.trunk[li](h)
            if (li + 1) == self.inject_at and self.has_x:
                if self.x_mode == "concat":
                    x_emb = self.x_adapter(x_std)
                    h = torch.cat([h, x_emb], dim=-1)
                elif self.x_mode == "residual":
                    h = h + self.x_adapter(x_std)
                elif self.x_mode == "film":
                    gamma = self.x_gamma(x_std)
                    beta  = self.x_beta(x_std)
                    h = gamma * h + beta

        y_head = self.head(h)

        if self.affine_sum:
            y_aff = self.affine_out(x_std)  # affine in standardized x
            return y_head + y_aff
        else:
            return y_head


class LateFusionMultilevelNet(nn.Module):
    def __init__(self, in_size, out_size, config, mean=None, std=None, *, chaos_dim=None, x_dim=None):
        super().__init__()
        assert chaos_dim is not None and x_dim is not None
        assert chaos_dim + x_dim == in_size

        self.chaos_dim, self.x_dim = int(chaos_dim), int(x_dim)
        self.has_x = self.x_dim > 0

        # --- hyperparams ---
        levels     = int(config["levels"])
        factor     = float(config["factor"])
        act_type   = type(ACTIVATION[config["activation"]])
        norm_key   = config.get("norm_layer", "none")
        Norm       = NORMLAYERS[norm_key]

        dim        = max(1, math.floor(factor * self.chaos_dim))
        trunk_out  = int(config.get("trunk_out", dim))

        self.x_mode   = config.get("x_mode", "residual")           # "concat" | "residual" | "film"
        x_proj_w      = int(config.get("x_proj", min(64, self.x_dim if self.x_dim>0 else 1)))
        head_lvls     = int(config.get("head_levels", 1))
        head_fact     = float(config.get("head_factor", 1.0))

        # NEW: affine parallel head
        self.affine_skip = bool(config.get("affine_skip", True))
        self.affine_from = config.get("affine_from", "x")          # "x" | "h" | "fuse" | "x_and_h"

        # --- multilevel trunk over chaos ---
        self.nets = nn.ModuleList(
            [LevelNet(self.chaos_dim, trunk_out, dim, level, norm_key, config["activation"])
             for level in range(levels)]
        )
        self.params_groups = [{"params": net.parameters()} for net in self.nets]

        # --- x adapters & head input ---
        if self.x_mode == "concat":
            if self.has_x:
                self.x_adapter = nn.Linear(self.x_dim, x_proj_w)
            head_in = trunk_out + (x_proj_w if self.has_x else 0)

        elif self.x_mode == "residual":
            if self.has_x:
                self.x_adapter = nn.Sequential(
                    nn.Linear(self.x_dim, x_proj_w), act_type(),
                    nn.Linear(x_proj_w, trunk_out)
                )
            head_in = trunk_out

        elif self.x_mode == "film":
            if self.has_x:
                self.x_gamma = nn.Linear(self.x_dim, trunk_out)
                self.x_beta  = nn.Linear(self.x_dim, trunk_out)
            head_in = trunk_out
        else:
            raise ValueError("x_mode must be 'concat', 'residual', or 'film'.")

        # --- nonlinear head MLP after fusion ---
        head_hidden = max(1, math.floor(head_fact * head_in))
        head_layers = []
        if head_lvls == 0:
            head_layers.append(nn.Linear(head_in, out_size))
        else:
            head_layers += [nn.Linear(head_in, head_hidden, bias=(Norm is nn.Identity)),
                            Norm(head_hidden),
                            act_type()]
            for _ in range(head_lvls - 1):
                head_layers += [nn.Linear(head_hidden, head_hidden, bias=(Norm is nn.Identity)),
                                Norm(head_hidden),
                                act_type()]
            head_layers += [nn.Linear(head_hidden, out_size)]
        self.head = nn.Sequential(*head_layers)

        # add adapters/head to param groups
        if self.has_x:
            if self.x_mode in ("concat", "residual"):
                self.params_groups.append({"params": self.x_adapter.parameters()})
            else:  # film
                self.params_groups.append({"params": list(self.x_gamma.parameters()) + list(self.x_beta.parameters())})
        self.params_groups.append({"params": self.head.parameters()})

        # --- affine parallel head (linear map) ---
        if self.affine_skip:
            # choose affine input dimensionality
            if self.affine_from == "x":
                aff_in = self.x_dim
            elif self.affine_from == "h":
                aff_in = trunk_out
            elif self.affine_from == "fuse":
                aff_in = head_in
            elif self.affine_from == "x_and_h":
                # if concat mode we could also use projected x; here we take raw x || h_trunk
                aff_in = self.x_dim + trunk_out
            else:
                raise ValueError("affine_from must be one of {'x','h','fuse','x_and_h'}")

            # if x_dim == 0 and user chose an x-based affine_from, fall back gracefully
            if aff_in == 0:
                # make affine a no-op that outputs zeros
                self.affine = nn.Identity()
                self.register_buffer("_affine_zero", torch.zeros(out_size))
                self._affine_is_identity = True
            else:
                self.affine = nn.Linear(aff_in, out_size)
                self.params_groups.append({"params": self.affine.parameters()})
                self._affine_is_identity = False

        # --- input standardization ---
        if mean is None: mean = torch.zeros(in_size)
        if std  is None: std  = torch.ones(in_size)
        mean = torch.as_tensor(mean, dtype=torch.float32)
        std  = torch.as_tensor(std,  dtype=torch.float32)
        assert mean.numel() == in_size and std.numel() == in_size

        self.register_buffer("input_mean_chaos", mean[:self.chaos_dim].clone())
        self.register_buffer("input_std_chaos",  std[:self.chaos_dim].clone())
        self.register_buffer("input_mean_x",     mean[self.chaos_dim:].clone())
        self.register_buffer("input_std_x",      std[self.chaos_dim:].clone())

    @staticmethod
    def _standardize(x, mean, std):
        return (x - mean) / (std + 1e-8)

    def forward(self, tensor):
        # split & standardize
        chaos = tensor[:, :self.chaos_dim]
        x     = tensor[:, self.chaos_dim:]

        chaos = self._standardize(chaos, self.input_mean_chaos, self.input_std_chaos)
        if self.has_x:
            x = self._standardize(x, self.input_mean_x, self.input_std_x)

        # trunk (reverse order like your MultilevelNet)
        res_tensors = None
        for li in range(len(self.nets) - 1, -1, -1):
            res_tensors = self.nets[li](chaos, res_tensors)
        h = res_tensors[-1]  # (N, trunk_out)

        # fuse x
        if self.has_x:
            if self.x_mode == "concat":
                x_emb = self.x_adapter(x)
                h_fuse = torch.cat([h, x_emb], dim=-1)
            elif self.x_mode == "residual":
                h_fuse = h + self.x_adapter(x)
            elif self.x_mode == "film":
                gamma = self.x_gamma(x)
                beta  = self.x_beta(x)
                h_fuse = gamma * h + beta
        else:
            h_fuse = h  # no-op

        # nonlinear head
        y_mlp = self.head(h_fuse)

        # affine skip
        if self.affine_skip:
            if self._affine_is_identity:
                y_aff = self._affine_zero.expand_as(y_mlp)
            else:
                if self.affine_from == "x":
                    v = x
                elif self.affine_from == "h":
                    v = h
                elif self.affine_from == "fuse":
                    v = h_fuse
                elif self.affine_from == "x_and_h":
                    v = torch.cat([x, h], dim=-1) if self.has_x else h
                y_aff = self.affine(v)
            return y_mlp + y_aff

        return y_mlp



import weakref

class ZFromY(nn.Module):
    """
    Computes Z_tk = sigma(tk, X_tk)^T * grad_X Y_tk, vectorized over the batch.
    Expects forward(input_cat) where input_cat = [X_tk, chaos_coeffs] if k>0, else just chaos.
    """
    def __init__(self, parent, k: int):
        super().__init__()
        self._parent = weakref.proxy(parent)   # NumericalBSDE
        self.k = k

    def forward(self, input_cat: torch.Tensor) -> torch.Tensor:
        P = self._parent
        device = input_cat.device
        N = input_cat.size(0)
    
        if self.k == 0 or P.dim_X[self.k] == 0:
            return torch.zeros((N, P.d), device=device, dtype=input_cat.dtype)
    
        C_t = P.dim_X[self.k]
        X     = input_cat[:, :C_t]
        chaos = input_cat[:, C_t:]
    
        # grad only w.r.t. X
        X = X.clone().detach().requires_grad_(True)
        input_for_Y = torch.cat([X, chaos.detach()], dim=1)
    
        # <-- key: ensure grads are recorded even if outer code is in no_grad()
        with torch.enable_grad():
            Y_tk = P.Y_NN_tk(input_for_Y)              # (N,1)
            with torch.cuda.amp.autocast(enabled=False):
                Y_sum = Y_tk.float().sum()
                grad_X = torch.autograd.grad(
                    Y_sum, X,
                    create_graph=self.training,        # True when training, False in eval
                    retain_graph=self.training,
                    allow_unused=True                  # <-- tolerate "unused"
                )[0]                                   # may be None
        if grad_X is None:
            grad_X = torch.zeros_like(X)
        else:
            grad_X = grad_X.to(input_cat.dtype)
    
        sigma = P.wienerchaos.sigma_all_j(P.tk, X)     # (N, d, C_t)
        Z = torch.bmm(sigma, grad_X.unsqueeze(-1)).squeeze(-1)  # (N, d)
        return Z