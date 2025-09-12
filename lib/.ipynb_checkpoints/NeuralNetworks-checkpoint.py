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

        inject_at = int(config.get("inject_at", levels))
        x_mode    = config.get("x_mode", "residual")           # "residual" | "concat" | "film"
        # if x_dim==0, make a harmless default (we won't build adapters anyway)
        x_proj_w  = int(config.get("x_proj", min(64, self.x_dim if self.x_dim > 0 else 1)))
        head_lvls = int(config.get("head_levels", 1))
        head_fact = float(config.get("head_factor", 1.0))
        assert 1 <= inject_at <= max(levels, 1), "inject_at must be in [1, levels]"

        self.x_mode = x_mode
        self.inject_at = inject_at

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

        # ---------- Param groups ----------
        groups = []
        groups.append({"params": [p for m in self.trunk for p in m.parameters()], "name": "trunk"})
        if self.has_x:
            if x_mode in ("concat", "residual"):
                groups.append({"params": self.x_adapter.parameters(), "name": "x_adapter"})
            else:  # film
                groups.append({"params": list(self.x_gamma.parameters()) + list(self.x_beta.parameters()),
                               "name": "x_adapter"})
        groups.append({"params": self.head.parameters()},)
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
            x = self._standardize(x, self.input_mean_x, self.input_std_x)

        # trunk up to inject_at
        h = chaos_coeffs
        for li in range(len(self.trunk)):
            h = self.trunk[li](h)
            if (li + 1) == self.inject_at and self.has_x:
                if self.x_mode == "concat":
                    x_emb = self.x_adapter(x)
                    h = torch.cat([h, x_emb], dim=-1)
                elif self.x_mode == "residual":
                    h = h + self.x_adapter(x)
                elif self.x_mode == "film":
                    gamma = self.x_gamma(x)
                    beta  = self.x_beta(x)
                    h = gamma * h + beta

        return self.head(h)


class LateFusionMultilevelNet(nn.Module):
    """
    Multilevel trunk over 'chaos_coeffs' (first chaos_dim features), then late fuse 'x'
    (last x_dim features) with one of:
      - x_mode='concat'   -> concat a projection of x to trunk features
      - x_mode='residual' -> add f(x) to trunk features (same width)
      - x_mode='film'     -> h = gamma(x) * h + beta(x)

    Config keys:
      - factor, levels, activation, norm_layer
      - trunk_out (default: dim=floor(factor*chaos_dim))
      - x_mode: 'residual' | 'concat' | 'film'   (default: 'residual')
      - x_proj: proj width for x in concat/residual (default: min(64, x_dim))
      - head_levels: hidden depth after fusion (default: 1)
      - head_factor: width multiplier for head wrt trunk_out (default: 1.0)
    """
    def __init__(self, in_size, out_size, config, mean=None, std=None, *, chaos_dim=None, x_dim=None):
        super().__init__()
        assert chaos_dim is not None and x_dim is not None, "Provide chaos_dim and x_dim."
        assert chaos_dim + x_dim == in_size, f"in_size must equal chaos_dim+x_dim (got {in_size} vs {chaos_dim}+{x_dim})"

        self.chaos_dim, self.x_dim = int(chaos_dim), int(x_dim)
        self.has_x = self.x_dim > 0

        levels     = int(config["levels"])
        factor     = float(config["factor"])
        act_type   = type(ACTIVATION[config["activation"]])
        norm_key   = config.get("norm_layer", "none")
        Norm       = NORMLAYERS[norm_key]

        dim        = max(1, math.floor(factor * self.chaos_dim))
        trunk_out  = int(config.get("trunk_out", dim))
        x_mode     = config.get("x_mode", "residual")
        x_proj_w   = int(config.get("x_proj", min(64, self.x_dim if self.x_dim > 0 else 1)))
        head_lvls  = int(config.get("head_levels", 1))
        head_fact  = float(config.get("head_factor", 1.0))

        self.x_mode = x_mode

        # ---------- Multilevel trunk over chaos_coeffs ----------
        self.nets = nn.ModuleList(
            [LevelNet(self.chaos_dim, trunk_out, dim, level, norm_key, config["activation"])
             for level in range(levels)]
        )
        self.params_groups = [{"params": net.parameters()} for net in self.nets]

        # ---------- x adapters & head input ----------
        if x_mode == "concat":
            if self.has_x:
                self.x_adapter = nn.Linear(self.x_dim, x_proj_w)
            head_in = trunk_out + (x_proj_w if self.has_x else 0)

        elif x_mode == "residual":
            if self.has_x:
                self.x_adapter = nn.Sequential(
                    nn.Linear(self.x_dim, x_proj_w), act_type(),
                    nn.Linear(x_proj_w, trunk_out)
                )
            head_in = trunk_out

        elif x_mode == "film":
            if self.has_x:
                self.x_gamma = nn.Linear(self.x_dim, trunk_out)
                self.x_beta  = nn.Linear(self.x_dim, trunk_out)
            head_in = trunk_out

        else:
            raise ValueError("x_mode must be 'concat', 'residual', or 'film'.")

        # ---------- head after fusion ----------
        head_hidden = max(1, math.floor(head_fact * head_in if x_mode == "concat" else head_fact * trunk_out))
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
            if x_mode in ("concat", "residual"):
                self.params_groups.append({"params": self.x_adapter.parameters()})
            else:  # film
                self.params_groups.append({"params": list(self.x_gamma.parameters()) + list(self.x_beta.parameters())})
        self.params_groups.append({"params": self.head.parameters()})

        # ---------- input standardization (separate for chaos/x) ----------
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
        Late fusion happens AFTER the multilevel trunk.
        """
        chaos = tensor[:, :self.chaos_dim]
        x     = tensor[:, self.chaos_dim:]

        chaos = self._standardize(chaos, self.input_mean_chaos, self.input_std_chaos)
        if self.has_x:
            x = self._standardize(x, self.input_mean_x, self.input_std_x)

        # Multilevel trunk (reverse order to match your MultilevelNet)
        res_tensors = None
        for li in range(len(self.nets) - 1, -1, -1):
            res_tensors = self.nets[li](chaos, res_tensors)

        h = res_tensors[-1]   # (N, trunk_out)

        # Late fuse x (no-op if has_x == False)
        if self.has_x:
            if self.x_mode == "concat":
                x_emb = self.x_adapter(x)
                h = torch.cat([h, x_emb], dim=-1)
            elif self.x_mode == "residual":
                h = h + self.x_adapter(x)
            elif self.x_mode == "film":
                gamma = self.x_gamma(x)
                beta  = self.x_beta(x)
                h = gamma * h + beta

        return self.head(h)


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