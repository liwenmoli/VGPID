import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalAvgPooling(nn.Module):
    def __init__(self):
        super(GlobalAvgPooling, self).__init__()

    def forward(self, x):
        return x.mean(dim=1)

class GeometricRedundancy(nn.Module):
    def __init__(self, input_dim, num_heads=1, dropout=0.1):
        super(GeometricRedundancy, self).__init__()

        self.attn_p_to_v = nn.MultiheadAttention(embed_dim=input_dim, num_heads=num_heads, dropout=dropout,
                                                 batch_first=True)
        self.attn_v_to_p = nn.MultiheadAttention(embed_dim=input_dim, num_heads=num_heads, dropout=dropout,
                                                 batch_first=True)
        self.layer_norm = nn.LayerNorm(input_dim)

        self.vib_encoder = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.fc_mu = nn.Linear(input_dim, input_dim)
        self.fc_logvar = nn.Linear(input_dim, input_dim)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def forward(self, x_p, x_v):
        q_p = x_p.unsqueeze(1)
        k_v = x_v.unsqueeze(1)
        q_v = x_v.unsqueeze(1)
        k_p = x_p.unsqueeze(1)

        fr1, _ = self.attn_p_to_v(query=q_p, key=k_v, value=k_v)
        fr2, _ = self.attn_v_to_p(query=q_v, key=k_p, value=k_p)
        fr1 = fr1.squeeze(1)
        fr2 = fr2.squeeze(1)

        h_align = (fr1 + fr2) / 2
        h_align = self.layer_norm(h_align)

        h = self.vib_encoder(h_align)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        fr_final = self.reparameterize(mu, logvar)

        return fr1, fr2, fr_final, mu, logvar

class VariationalBranch(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.1):
        super(VariationalBranch, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.fc_mu = nn.Linear(hidden_dim, hidden_dim)
        self.fc_logvar = nn.Linear(hidden_dim, hidden_dim)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        u = self.reparameterize(mu, logvar)
        return u, mu, logvar

class SumFusion(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SumFusion, self).__init__()
        self.fc_x = nn.Linear(input_dim, output_dim)
        self.fc_y = nn.Linear(input_dim, output_dim)
        self.act = nn.ReLU()

    def forward(self, x, y):
        out_x = self.fc_x(x)
        out_y = self.fc_y(y)
        output = self.act(out_x + out_y)
        return output

class ConcatFusion(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(ConcatFusion, self).__init__()
        self.fc_out = nn.Linear(input_dim * 2, output_dim)
        self.act = nn.ReLU()

    def forward(self, x, y):
        cat_feat = torch.cat((x, y), dim=1)
        output = self.act(self.fc_out(cat_feat))
        return output

class ClassificationHead(nn.Module):
    def __init__(self, input_dim, num_classes, dropout=0.1):
        super(ClassificationHead, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, num_classes)
        )

    def forward(self, x):
        return self.net(x)

class OrthogonalLoss(nn.Module):
    def __init__(self):
        super(OrthogonalLoss, self).__init__()

    def forward(self, x, y):
        x_norm = F.normalize(x, p=2, dim=1)
        y_norm = F.normalize(y, p=2, dim=1)
        cosine = torch.sum(x_norm * y_norm, dim=1)
        loss = torch.mean(torch.abs(cosine))
        return loss

class PIDWeightedFusion(nn.Module):
    def __init__(self, input_dim, output_dim, fusion_type='concat'):
        super(PIDWeightedFusion, self).__init__()
        self.fusion_type = fusion_type

        if self.fusion_type == 'concat':
            self.fc_in_dim = input_dim * 4
        elif self.fusion_type == 'sum':
            self.fc_in_dim = input_dim
        else:
            raise ValueError(f"不支持的融合类型: {fusion_type}，请选择 'concat' 或 'sum'")

        hidden_dim = output_dim * 2

        self.net = nn.Sequential(
            nn.Linear(self.fc_in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, u_p, u_v, s, fr, weights):
        if not isinstance(weights, torch.Tensor):
            weights = torch.tensor(weights, device=u_p.device, dtype=u_p.dtype)

        feat_u_p = u_p * weights[0]
        feat_u_v = u_v * weights[1]
        feat_s   = s   * weights[2]
        feat_fr  = fr  * weights[3]

        if self.fusion_type == 'concat':
            f_mixed = torch.cat([feat_u_p, feat_u_v, feat_s, feat_fr], dim=1)
        else:
            f_mixed = feat_u_p + feat_u_v + feat_s + feat_fr

        output = self.net(f_mixed)
        return output