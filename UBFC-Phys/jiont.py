import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Cross-Attention ----------
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# Cross-Attention (Improved)
# =========================
class CrossAttention(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.scale = dim ** 0.5
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, Q, K):
        """
        Q: [B, Lq, D]
        K: [B, Lk, D]
        """
        q = self.q_proj(Q)
        k = self.k_proj(K)
        v = self.v_proj(K)

        attn = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) / self.scale,
            dim=-1
        )
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)   # [B, Lq, D]

        # Residual + LayerNorm
        return self.norm(out + Q)


# =====================================
# Gated Residual Self-Attention Fusion
# =====================================
class GatedResidualFusion(nn.Module):
    """
    Input : K ∈ [B, N, D]
    Output: fused ∈ [B, D]
    """
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.W = nn.Linear(input_dim, hidden_dim)
        self.u = nn.Parameter(torch.randn(hidden_dim))

        # Channel-wise gate
        self.gate_fc = nn.Linear(input_dim, input_dim)

    def forward(self, K):
        """
        K: [B, N, D]
        """
        # Attention
        u_t = torch.tanh(self.W(K))                     # [B, N, H]
        alpha = torch.softmax(torch.matmul(u_t, self.u), dim=1)  # [B, N]
        alpha_exp = alpha.unsqueeze(-1)                 # [B, N, 1]

        s_attn = torch.sum(alpha_exp * K, dim=1)        # [B, D]
        s_res = torch.mean(K, dim=1)                    # [B, D]

        # Channel-wise gate
        g = torch.sigmoid(self.gate_fc(s_attn + s_res)) # [B, D]
        fused = g * s_attn + (1 - g) * s_res

        return fused, alpha, g


# =========================
# Hybrid Fusion Network
# =========================
class HybridFusionNet(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=128, dropout=0.1):
        super().__init__()
        # 建议在 HybridFusionNet 的 __init__ 中增加自注意力层
        self.self_attn_a = nn.MultiheadAttention(64, 4, batch_first=True)
        self.self_attn_b = nn.MultiheadAttention(64, 4, batch_first=True)
        self.self_attn_c = nn.MultiheadAttention(64, 4, batch_first=True)
        self.input_dim = input_dim

        # -------- Cross-Attention modules --------
        self.cross_attentions = nn.ModuleDict({
            'a_b': CrossAttention(input_dim, dropout),
            'a_c': CrossAttention(input_dim, dropout),
            'b_a': CrossAttention(input_dim, dropout),
            'b_c': CrossAttention(input_dim, dropout),
            'c_a': CrossAttention(input_dim, dropout),
            'c_b': CrossAttention(input_dim, dropout),
        })

        # -------- Relation Embeddings --------
        self.rel_emb = nn.ParameterDict({
            'a_b': nn.Parameter(torch.randn(1, 1, input_dim)),
            'a_c': nn.Parameter(torch.randn(1, 1, input_dim)),
            'b_a': nn.Parameter(torch.randn(1, 1, input_dim)),
            'b_c': nn.Parameter(torch.randn(1, 1, input_dim)),
            'c_a': nn.Parameter(torch.randn(1, 1, input_dim)),
            'c_b': nn.Parameter(torch.randn(1, 1, input_dim)),
        })

        # -------- Hierarchical Self-Attention --------
        self.self_att = GatedResidualFusion(input_dim, hidden_dim)

    def forward(self, x_e, x_v, x_en):
        """
        x_e : [B, 3, 32]
        x_v : [B, 3, 32]
        x_en: [B, 2, 32]
        """
        # 1. 先进行模态内精炼 (Self-Attention)
        x_e, _ = self.self_attn_a(x_e, x_e, x_e)   # [B, 3, 32]
        x_v, _ = self.self_attn_b(x_v, x_v, x_v)   # [B, 3, 32]
        x_en, _ = self.self_attn_c(x_en, x_en, x_en) # [B, 2, 32]
        # ---------- Cross-Attention ----------
        XA = torch.cat([
            self.cross_attentions['a_b'](x_e, x_v) + self.rel_emb['a_b'],
            self.cross_attentions['a_c'](x_e, x_en) + self.rel_emb['a_c'],
        ], dim=1)   # [B, 6, D]

        XB = torch.cat([
            self.cross_attentions['b_a'](x_v, x_e) + self.rel_emb['b_a'],
            self.cross_attentions['b_c'](x_v, x_en) + self.rel_emb['b_c'],
        ], dim=1)   # [B, 6, D]

        XC = torch.cat([
            self.cross_attentions['c_a'](x_en, x_e) + self.rel_emb['c_a'],
            self.cross_attentions['c_b'](x_en, x_v) + self.rel_emb['c_b'],
        ], dim=1)   # [B, 4, D]

        # ---------- Hierarchical Fusion ----------
        s_A, alpha_A, _ = self.self_att(XA)  # [B, D]
        s_B, alpha_B, _ = self.self_att(XB)  # [B, D]
        s_C, alpha_C, _ = self.self_att(XC)  # [B, D]

        S = torch.stack([s_A, s_B, s_C], dim=1)  # [B, 3, D]
        s, alpha_global, g = self.self_att(S)   # [B, D]

        return s, {
            "alpha_A": alpha_A,
            "alpha_B": alpha_B,
            "alpha_C": alpha_C,
            "alpha_global": alpha_global,
            "gate": g
        }


# =========================
# Quick Test
# =========================
if __name__ == "__main__":
    B = 16
    x_ST = torch.randn(B, 4, 64)
    x_TF = torch.randn(B, 4, 64)
    x_RPPG = torch.randn(B, 2, 64)

    model = HybridFusionNet(input_dim=64, hidden_dim=128)
    s, attn_info = model(x_ST, x_TF, x_RPPG)

    print("Output shape:", s.shape)  # [16, 32]

