import torch
import math
import torch.nn as nn

@torch.compile
def SoftMax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    max_x = torch.max(x, dim=dim, keepdim=True).values
    safe_x = x - max_x
    nom = torch.exp(safe_x)
    denom = torch.sum(nom, dim=dim, keepdim=True)
    final = (nom/denom)
    return final

#---------------------------------------
@torch.compile
def Sigmoid(x: torch.Tensor) -> torch.Tensor:
              return 1.0/(1.0 + torch.exp(-x))
     

#---------------------------------------
@torch.compile
def GeLU(x: torch.Tensor) -> torch.Tensor:
     
            c1 = math.sqrt(2/math.pi)
            c2 = 0.044715
            inner = c1 * (x+c2*torch.pow(x, 3.0))
            return 0.5*x*(1.0 + torch.tanh(inner))

#---------------------------------------
class GeLUMax(torch.autograd.Function):

       @staticmethod
       def forward(ctx, x):
            gelu = GeLU(x)
            ctx.save_for_backward(x)
            return gelu

       @staticmethod
       def backward(ctx, grad_out):
              (x,) = ctx.saved_tensors
              c1 = math.sqrt(2/math.pi)
              c2 = 0.044715
              u = c1 *(x+c2*(x**3))
              p = c1*(1+c2*3*x**2)
              sech = (1/((torch.cosh(u)**2)))
              derivative_GeLU = 0.5*(1 + torch.tanh(u)) + 0.5*x*sech*p
              return grad_out * derivative_GeLU
       
def fused_gelu(x):
     return GeLUMax.apply(x)      

#---------------------------------------
@torch.compile
def GeGLU(x: torch.Tensor, num_split=2) -> torch.Tensor:
            x, gate = x.chunk(num_split, dim=-1)
            gate = GeLU(gate)
            return x * gate

#----------------------------------------
@torch.compile
def SiLU(x: torch.Tensor) -> torch.Tensor:
       final = x * Sigmoid(x)
       return final
       
#----------------------------------------
class SwiGLU(nn.Module):
    def __init__(
        self, 
        Embedding_dimension, 
        Expansion=8/3,
                 ):
        
        super().__init__()

        hidden_dimension = int(Embedding_dimension*Expansion)
        self.hidden_dimension = ((hidden_dimension + 127) // 128) * 128
        self.w_Combined_Gate_Value = nn.Linear(

                Embedding_dimension, 
                self.hidden_dimension * 2,
                bias=False

                )
        self.w_out = nn.Linear(
                self.hidden_dimension, 
                Embedding_dimension,
                bias=False
                               )

    def forward(self, x):
        combined = self.w_Combined_Gate_Value(x)
        gate, value = combined.chunk(2, dim=-1)
        return self.w_out(SiLU(gate)*value)

#----------------------------------------
@torch.compile
def ReLU(x: torch.Tensor) -> torch.Tensor:
       final = torch.clamp(x, min=0)
       return final

#----------------------------------------
@torch.compile
def ReGLU(x: torch.Tensor, num_split = 2) -> torch.Tensor:
       x, gate = x.chunk(num_split, dim=-1)
       gate = ReLU(gate)
       return x * gate
       
#----------------------------------------
@torch.compile
def SoftPlus(x: torch.Tensor) -> torch.Tensor:
       return torch.where(
              x>0,
              x + torch.log1p(torch.exp(-x)),  
              torch.log1p(torch.exp(x))   
        )

#----------------------------------------
@torch.compile
def ELiSH(x: torch.Tensor) -> torch.Tensor:

       sig = Sigmoid(x)
       pos_branch = x*sig
       neg_branch = (torch.exp(x)-1.0)*sig

       return torch.where(
              x>=0,
              pos_branch,
              neg_branch
       )

#----------------------------------------
@torch.compile
def SeLU(x: torch.Tensor) -> torch.Tensor:
       λ = 1.0507009873554805
       Alpha = 1.6732632423543772
       neg_branch = λ * Alpha * (torch.exp(torch.clamp(x, max=0.0))-1.0)
       pos_branch = x * λ
       return torch.where(
              x>0,
              pos_branch,
              neg_branch
       )

#----------------------------------------
@torch.compile
def ELU(x: torch.Tensor) -> torch.Tensor:
       Alpha = float(1.0)
       neg_branch = Alpha * (torch.exp(x)-1)
       pos_branch = x

       return torch.where(
              x>0,
              pos_branch,
              neg_branch
       )

#----------------------------------------
@torch.compile
def Tanh(x: torch.Tensor) -> torch.Tensor:
       pos_branch = (1.0 - torch.exp(-2.0 * x))/(1.0 + torch.exp(-2.0 * x))
       neg_branch = (torch.exp(2.0 * x) - 1.0)/(1.0 + torch.exp(2.0 * x))

       return torch.where(
              x>=0,
              pos_branch,
              neg_branch
       )

#----------------------------------------
class BinaryStepFunction(torch.autograd.Function):
       @staticmethod
       def forward(ctx, x: torch.Tensor) -> torch.Tensor:
              return (x >= 0).to(dtype=x.dtype)

       @staticmethod
       def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
              return grad_output

@torch.compile
def binary_step_trainable(x: torch.Tensor) -> torch.Tensor:
    return BinaryStepFunction.apply(x)

#----------------------------------------
class RectifiedParametricSigmoidInits(nn.Module):
       def __init__(
              self,
              Alpha: float = 0.5,
              Lambd: float = 1.0507,
              sigma: float = 1.0,
              mu: float = 0.0,
              Beta: float = 1.0,
       ):
              super().__init__()
              self.Alpha = nn.Parameter(torch.tensor(Alpha))
              self.Lambd = nn.Parameter(torch.tensor(Lambd))
              self.sigma = nn.Parameter(torch.tensor(sigma))
              self.mu = nn.Parameter(torch.tensor(mu))
              self.Beta = nn.Parameter(torch.tensor(Beta))

       
       def forward(self, x: torch.Tensor) -> torch.Tensor:
              x_centered = x - self.mu
              sigma = self.sigma.abs().clamp_min(1e-7)
              z = torch.sgn(x_centered) * (torch.abs(x_centered)/sigma).pow(self.Beta)
              activation = 2 * self.Alpha * x + (1.0 -2.0 * self.Alpha) * (x - self.Lambd) * Sigmoid(z)

              return torch.where(
                   x>=self.Lambd, 
                   activation, 
                   torch.zeros_like(x)
                   )
       
#----------------------------------------
def Gaussian(x: torch.Tensor) -> torch.Tensor:
       out = torch.exp(-(x**2))
       return out

#----------------------------------------
def Sinusoid(x: torch.Tensor) -> torch.Tensor:
       return torch.sin(x)

#----------------------------------------
@torch.compile
def LeakyReLU(x: torch.Tensor) -> torch.Tensor:
       pos_branch = x
       neg_branch = 0.01*x

       return torch.where(
              x<=0,
              neg_branch,
              pos_branch
       )

#----------------------------------------
class ParametricReLU(nn.Module):
    def __init__(self, num_parameters: int = 1, init_alpha: float = 0.25):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init_alpha))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.maximum(x, self.weight * x)

#----------------------------------------

SQRT_2 = 1.4142135623730951
INV_SQRT_2PI = 0.3989422804014327
GELU_C1 = math.sqrt(2.0 / math.pi)
GELU_C2 = 0.044715

#----------------------------------------
class FusedSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        sig = torch.sigmoid(x)
        y = x * sig
        ctx.save_for_backward(x, sig)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, sig = ctx.saved_tensors
        grad_x = grad_out * (sig + x * sig * (1 - sig))
        return grad_x


def fused_silu(x):
    return FusedSiLU.apply(x)

#----------------------------------------
class FusedGeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        val, gate = x.chunk(2, dim=-1)         
        gelu_gate = GeLU(gate)                
        u = GELU_C1 * (gate + GELU_C2 * gate.pow(3))
        t = torch.tanh(u)                        
        y = val * gelu_gate
        ctx.save_for_backward(val, gate, t)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        val, gate, t = ctx.saved_tensors
        gelu_gate = 0.5 * gate * (1.0 + t)
        du_dg = GELU_C1 * (1.0 + 3.0 * GELU_C2 * gate.pow(2))
        dgelu_dgate = 0.5 * (1.0 + t) + 0.5 * gate * (1.0 - t * t) * du_dg
        grad_val = grad_out * gelu_gate
        grad_gate = grad_out * val * dgelu_dgate
        return torch.cat([grad_val, grad_gate], dim=-1)

def fused_geglu(x):
    return FusedGeGLU.apply(x)

#----------------------------------------
class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        x32 = x.float()
        rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (x32 * rms) * weight.float()
        ctx.save_for_backward(x, weight, rms)
        return y.to(x.dtype)
    
    @staticmethod
    def backward(ctx, grad_out):
        x, weight, rms = ctx.saved_tensors
        d = x.shape[-1]
        x32, g = x.float(), grad_out.float()
        grad_weight = (g * (x32 * rms)).reshape(-1, d).sum(0)
        gx = g * weight.float()
        mean_term = (gx * x32).sum(dim=-1, keepdim=True) / d
        grad_x = rms * (gx - x32 * rms * rms * mean_term)
        return grad_x.to(x.dtype), grad_weight.to(weight.dtype), None

class FusedRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x):
        return _FusedRMSNormFn.apply(x, self.weight, self.eps)

#----------------------------------------
class FusedMoAGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, value, router_logits):
        router = SoftMax(router_logits, dim=-1)
        w_gelu, w_selu, w_silu = router.unbind(dim=-1)

        gelu = GeLU(gate)
        sig = Sigmoid(gate)
        u = GELU_C1 * (gate + GELU_C2 * gate.pow(3))
        t = torch.tanh(u)
        silu = gate * sig
        selu = SeLU(gate)
       

        mix = (w_gelu.unsqueeze(-1)*gelu + w_selu.unsqueeze(-1)*selu
               + w_silu.unsqueeze(-1)*silu)
        out = mix * value

        ctx.save_for_backward(gate, value, router, t, sig)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        gate, value, router, t, sig = ctx.saved_tensors
        w_gelu, w_selu, w_silu = [w.unsqueeze(-1) for w in router.unbind(dim=-1)]

        gelu = 0.5*gate*(1.0+t)
        silu = sig*gate
        selu = SeLU(gate)

        mix = w_gelu*gelu + w_silu*silu + w_selu*selu
        grad_value = grad_out*mix
        grad_mix = grad_out*value
        λ = 1.0507009873554805
        Alpha = 1.6732632423543772
        derive_pos = λ
        derive_neg = λ*Alpha*torch.exp(gate)
        derivate_gate_u = GELU_C1*(1+GELU_C2*3*gate.pow(2))
        derivate_gate_gelu = 0.5*(1.0+t) + 0.5*gate*(1.0-t*t)*derivate_gate_u
        derivate_gate_selu = torch.where(
                      gate>0,
                      torch.full_like(gate, derive_pos),
                      derive_neg
               )
        derivate_gate_silu = sig + gate*sig*(1-sig)
        mixing_derivs = w_gelu*derivate_gate_gelu + w_silu*derivate_gate_silu + w_selu*derivate_gate_selu
        grad_gate = mixing_derivs*grad_mix

        acts = torch.stack([gelu, selu, silu], dim=-1)
        grad_w = (grad_mix.unsqueeze(-1)*acts).sum(dim=-2)
        dot = (router*grad_w).sum(dim=-1, keepdim=True)
        grad_router_logits = router*(grad_w-dot)

        return grad_gate, grad_value, grad_router_logits



def fused_moa_glu(gate, value, router_logits):
    return FusedMoAGLU.apply(gate, value, router_logits)

#----------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    g = torch.randn(3,5,6, dtype=torch.double, requires_grad=True)
    v = torch.randn(3,5,6, dtype=torch.double, requires_grad=True)
    r = torch.randn(3,5,3, dtype=torch.double, requires_grad=True)
    ok = torch.autograd.gradcheck(fused_moa_glu, (g,v,r), eps=1e-6, atol=1e-4, rtol=1e-3)
    print("PASS" if ok else "FAIL")

#----------------------------------------
class MoA_GLU(nn.Module):
    def __init__(
        self, 
        Embedding_dimension, 
        Exp=8/3,
                 ):
        super().__init__()

        hidden_dimension = int(Embedding_dimension*Exp)
        self.hidden_dimension = ((hidden_dimension + 127) // 128) * 128
        #for a Hidden dim of a multiple of 4, easier for tensor cores nga 
        self.w_Combined_Gate_Value = nn.Linear(
                Embedding_dimension, 
                self.hidden_dimension * 2,
                bias=False
                )
        
        self.w_out = nn.Linear(
                self.hidden_dimension, 
                Embedding_dimension,
                bias=False
                               )
        self.w_router = nn.Linear(Embedding_dimension, 3, bias=False)
        #5 will be the number of functions the router can use
        self.acts = [
            GeLU,
            SeLU,
            SiLU,
                     ]
    
    def forward(self, x):
        combined = self.w_Combined_Gate_Value(x)
        gate, value = combined.chunk(2, dim=-1)
        Routing_probs = SoftMax(self.w_router(x), dim=-1)
        Routing_probs_Split = Routing_probs.split(1, dim=-1)
        Gate_out = sum(p *act(gate) for p, act in zip(Routing_probs_Split, self.acts))

        return self.w_out(Gate_out*value)

#----------------------------------------
class MoA_GLU_Fused(nn.Module):
    def __init__(
              self, 
              E, 
              Exp=8/3
              ):
        
        super().__init__()
        
        h=int(E*Exp); self.h=((h+127)//128)*128
        self.w_Combined_Gate_Value = nn.Linear(E, self.h*2, bias=False)
        self.w_out = nn.Linear(self.h, E, bias=False)
        self.w_router = nn.Linear(E, 3, bias=False)

    
    def forward(self, x):
       combined = self.w_Combined_Gate_Value(x)
       router_logits = self.w_router(x)
       if combined.is_cuda and combined.dtype != torch.float64:
              mixed = FusedMoAGLUTriton.apply(combined, router_logits)
       else:
           gate, value = combined.chunk(2, dim=-1)
           mixed = fused_moa_glu(gate, value, router_logits)
       return self.w_out(mixed)
    
#----------------------------------------

if __name__ == "__main__":
       E=32
       orig = MoA_GLU(E).double(); fused = MoA_GLU_Fused(E).double()
       fused.w_Combined_Gate_Value.load_state_dict(orig.w_Combined_Gate_Value.state_dict())
       fused.w_out.load_state_dict(orig.w_out.state_dict())
       fused.w_router.load_state_dict(orig.w_router.state_dict())
       x1 = torch.randn(3,5,E, dtype=torch.double, requires_grad=True)
       x2 = x1.detach().clone().requires_grad_(True)
       y1, y2 = orig(x1), fused(x2)
       print("forward max abs diff:", (y1-y2).abs().max().item())
       y1.sum().backward(); y2.sum().backward()
       print("grad_x max abs diff:", (x1.grad-x2.grad).abs().max().item())


#----------------------------------------
def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    X = X / (X.norm() + 1e-7)
    t = X.size(0) > X.size(1)
    if t: X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if t else X

import triton
import triton.language as tl

_C1 = 0.7978845608028654      
_C2 = 0.044715                
_L  = 1.0507009873554805      
_A  = 1.6732632423543772      
_BLOCK = 1024

#----------------------------------------
@triton.jit
def _moa_glu_fwd(gv_ptr, router_ptr, out_ptr, H,
                 C1: tl.constexpr, C2: tl.constexpr, L: tl.constexpr, A: tl.constexpr,
                 BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    x = tl.load(gv_ptr + row * 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(gv_ptr + row * 2 * H + H + offs, mask=mask, other=0.0).to(tl.float32)
    w0 = tl.load(router_ptr + row * 3)        # gelu
    w1 = tl.load(router_ptr + row * 3 + 1)    # selu
    w2 = tl.load(router_ptr + row * 3 + 2)    # silu

    sig = tl.sigmoid(x)
    t = 2.0 * tl.sigmoid(2.0 * C1 * (x + C2 * x * x * x)) - 1.0      # tanh
    gelu = 0.5 * x * (1.0 + t)
    silu = x * sig
    selu = L * tl.where(x > 0, x, A * (tl.exp(tl.minimum(x, 0.0)) - 1.0))
    out = (w0 * gelu + w1 * selu + w2 * silu) * v
    tl.store(out_ptr + row * H + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

#----------------------------------------
@triton.jit
def _moa_glu_bwd(gv_ptr, router_ptr, go_ptr, ggv_ptr, grl_ptr, H,
                 C1: tl.constexpr, C2: tl.constexpr, L: tl.constexpr, A: tl.constexpr,
                 BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    w0 = tl.load(router_ptr + row * 3)
    w1 = tl.load(router_ptr + row * 3 + 1)
    w2 = tl.load(router_ptr + row * 3 + 2)
    acc0 = tl.zeros([BLOCK], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, H, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < H
        x = tl.load(gv_ptr + row * 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(gv_ptr + row * 2 * H + H + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(x)
        t = 2.0 * tl.sigmoid(2.0 * C1 * (x + C2 * x * x * x)) - 1.0
        ex = tl.exp(tl.minimum(x, 0.0))
        gelu = 0.5 * x * (1.0 + t)
        silu = x * sig
        selu = L * tl.where(x > 0, x, A * (ex - 1.0))
        mix = w0 * gelu + w1 * selu + w2 * silu

        d_gelu = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * C1 * (1.0 + 3.0 * C2 * x * x)
        d_silu = sig + x * sig * (1.0 - sig)
        d_selu = tl.where(x > 0, L, L * A * ex)
        dmix = w0 * d_gelu + w1 * d_selu + w2 * d_silu

        gmix = go * v
        tl.store(ggv_ptr + row * 2 * H + offs, (dmix * gmix).to(ggv_ptr.dtype.element_ty), mask=mask)
        tl.store(ggv_ptr + row * 2 * H + H + offs, (go * mix).to(ggv_ptr.dtype.element_ty), mask=mask)
        acc0 += gmix * gelu
        acc1 += gmix * selu
        acc2 += gmix * silu

    gw0 = tl.sum(acc0, axis=0)
    gw1 = tl.sum(acc1, axis=0)
    gw2 = tl.sum(acc2, axis=0)
    dot = w0 * gw0 + w1 * gw1 + w2 * gw2
    tl.store(grl_ptr + row * 3, w0 * (gw0 - dot))
    tl.store(grl_ptr + row * 3 + 1, w1 * (gw1 - dot))
    tl.store(grl_ptr + row * 3 + 2, w2 * (gw2 - dot))

#----------------------------------------
class FusedMoAGLUTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gv, router_logits):
        lead, H = gv.shape[:-1], gv.shape[-1] // 2
        gv2 = gv.contiguous().view(-1, 2 * H)
        router = torch.softmax(router_logits.float(), dim=-1).reshape(-1, 3).contiguous()
        out = torch.empty(gv2.shape[0], H, device=gv.device, dtype=gv.dtype)
        _moa_glu_fwd[(gv2.shape[0], triton.cdiv(H, _BLOCK))](
            gv2, router, out, H, C1=_C1, C2=_C2, L=_L, A=_A, BLOCK=_BLOCK)
        ctx.save_for_backward(gv2, router)
        ctx.lead, ctx.rl_dtype = lead, router_logits.dtype
        return out.view(*lead, H)

    @staticmethod
    def backward(ctx, grad_out):
        gv2, router = ctx.saved_tensors
        H = gv2.shape[1] // 2
        go = grad_out.contiguous().view(-1, H)
        ggv = torch.empty_like(gv2)
        grl = torch.empty_like(router)
        _moa_glu_bwd[(gv2.shape[0],)](
            gv2, router, go, ggv, grl, H, C1=_C1, C2=_C2, L=_L, A=_A, BLOCK=_BLOCK)
        return ggv.view(*ctx.lead, 2 * H), grl.view(*ctx.lead, 3).to(ctx.rl_dtype)

#----------------------------------------
class SituAndMul(nn.Module):
    def __init__(self,
                Embedding_dimension,
                hidden_dimension,
                beta = 0.1
          ):
        
        super().__init__()
        self.Embed_dim = Embedding_dimension
        self.hidden_dimension = ((hidden_dimension + 127) // 128) * 128
        self.beta = beta
        self.w_Combined_Gate_Value = nn.Linear(
                        Embedding_dimension, 
                        self.hidden_dimension * 2,
                        bias=False
                        )
        self.w_out = nn.Linear(
                        self.hidden_dimension, 
                        Embedding_dimension,
                        bias=False)

    def forward(self, x):
        combined = self.w_Combined_Gate_Value(x)
        gate, value = torch.chunk(combined, 2, dim=-1)
        sig =  1.0/((1.0)+torch.exp(-(gate)))
        tanh = torch.tanh(value/self.beta)
        final = sig * tanh
        out = self.w_out(final)
        return out

#----------------------------------------
class KimiRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        KimiRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * \
            torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

#----------------------------------------
class ExpertMLP(nn.Module):
    def __init__(self, Embedding_dim, inter, device=None, dtype=None):
        super().__init__()
        self.gate_projection = nn.Linear(Embedding_dim, inter, bias=False, device=device, dtype=dtype)
        self.up_projection = nn.Linear(Embedding_dim, inter, bias=False, device=device, dtype=dtype)
        self.down_projection = nn.Linear(inter, Embedding_dim, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.down_projection(SiLU(self.gate_projection(x)) * self.up_projection(x))


class Sparse_Moe(nn.Module):
    def __init__(
        self,
        Embedding_dim,
        device=None,
        dtype=None
        ):

        super().__init__()
        c = KimiLinearConfig
        self.Sigmoid = Sigmoid
        self.num_experts, self.top_k = c.num_experts, c.num_experts_per_token
        self.scale, self.renorm = c.routed_scaling_factor, c.moe_renormalize

        self.router = nn.Linear(Embedding_dim, self.num_experts, bias=False, device=device)

        nn.init.normal_(self.router.weight, std=0.02)        
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts, device=device))
        self.register_buffer("expert_load", torch.zeros(self.num_experts, dtype=torch.long, device=device),
                             persistent=False)

        self.experts = nn.ModuleList(
            [ExpertMLP(Embedding_dim, c.moe_intermediate_size, device=device, dtype=dtype)
             for _ in range(self.num_experts)])
        self.shared_experts = (ExpertMLP(Embedding_dim, c.moe_intermediate_size * c.num_shared_experts,
                                         device=device, dtype=dtype)
                               if c.num_shared_experts else None)
    def forward(x, self):
        is_shape = x.shape
        x = x.reshape(-1, is_shape[-1])

        with torch.autocast("cuda", enable=False):
            scores = nn.functional.linear(x.float(), self.router.weight.float()).sigmoid()
        _, idx = (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1)  
        w = scores.gather(1, idx)                               
        if self.renorm:
            w = w / (w.sum(-1, keepdim=True) + 1e-20)
        w = w * self.scale

        if self.training:
            self.expert_load += torch.bincount(idx.flatten(), minlength=self.num_experts)

        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if tok.numel():
                out.index_add_(0, tok, (expert(x[tok]) * w[tok, slot, None]).to(out.dtype))
        if self.shared_experts is not None:
            out = out + self.shared_experts(x).to(out.dtype)
        return out.reshape(is_shape)

    @torch.no_grad()
    def update_bias(self, rate=1e-3):
        load = self.expert_load.float()
        self.e_score_correction_bias += rate * (load.mean() - load).sign()  
        self.expert_load.zero_()
