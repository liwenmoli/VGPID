import torch
import torch.nn as nn
from GPID.models.encoder import SignalTransformerEncoder
from GPID.models.modules import (
    GlobalAvgPooling, SumFusion, ConcatFusion, ClassificationHead,
    GeometricRedundancy, VariationalBranch,
    PIDWeightedFusion
)

class MultimodalNetwork(nn.Module):
    def __init__(self, config):
        super(MultimodalNetwork, self).__init__()

        self.encoder_p = SignalTransformerEncoder(input_dim=config.input_dim, d_model=config.d_model,
                                                  nhead=config.nhead, num_layers=config.num_layers,
                                                  dropout=config.dropout)
        self.encoder_v = SignalTransformerEncoder(input_dim=config.input_dim, d_model=config.d_model,
                                                  nhead=config.nhead, num_layers=config.num_layers,
                                                  dropout=config.dropout)
        self.pooling = GlobalAvgPooling()
        self.redundancy_extractor = GeometricRedundancy(input_dim=config.d_model, num_heads=2, dropout=config.dropout)

        self.unique_extractor_p = VariationalBranch(input_dim=config.d_model, hidden_dim=config.d_model,
                                                    dropout=config.dropout)
        self.unique_extractor_v = VariationalBranch(input_dim=config.d_model, hidden_dim=config.d_model,
                                                    dropout=config.dropout)

        self.synergy_extractor = VariationalBranch(
            input_dim=config.d_model,
            hidden_dim=config.d_model,
            dropout=config.dropout
        )

        self.align_r_to_p = nn.Linear(config.d_model, config.d_model)
        self.align_r_to_v = nn.Linear(config.d_model, config.d_model)

        self.fusion_type = config.fusion_type
        if self.fusion_type == 'sum':
            self.fusion_layer = SumFusion(input_dim=config.d_model, output_dim=config.fusion_hidden_dim)
        elif self.fusion_type == 'concat':
            self.fusion_layer = ConcatFusion(input_dim=config.d_model, output_dim=config.fusion_hidden_dim)

        self.pid_fusion_layer = PIDWeightedFusion(
            input_dim=config.d_model,
            output_dim=config.fusion_hidden_dim,
            fusion_type=config.pid_fusion_type
        )

        self.head_p = ClassificationHead(input_dim=config.d_model, num_classes=config.num_classes)
        self.head_v = ClassificationHead(input_dim=config.d_model, num_classes=config.num_classes)
        self.head_fusion = ClassificationHead(input_dim=config.fusion_hidden_dim, num_classes=config.num_classes)
        self.head_redundancy = ClassificationHead(input_dim=config.d_model, num_classes=config.num_classes)

        self.head_unique_p = ClassificationHead(input_dim=config.d_model, num_classes=config.num_classes)
        self.head_unique_v = ClassificationHead(input_dim=config.d_model, num_classes=config.num_classes)
        self.head_synergy = ClassificationHead(input_dim=config.d_model, num_classes=config.num_classes)

        self.head_up_r = ClassificationHead(input_dim=config.d_model * 2, num_classes=config.num_classes)
        self.head_uv_r = ClassificationHead(input_dim=config.d_model * 2, num_classes=config.num_classes)

        self.head_final = ClassificationHead(input_dim=config.fusion_hidden_dim, num_classes=config.num_classes)

    def forward(self, x_p, x_v, pid_weights=None):
        if pid_weights is None:
            pid_weights = [0.25, 0.25, 0.25, 0.25]

        feat_p = self.pooling(self.encoder_p(x_p))
        feat_v = self.pooling(self.encoder_v(x_v))

        fr1, fr2, fr_sampled, mu_r, logvar_r = self.redundancy_extractor(feat_p, feat_v)

        p_unique_input = feat_p - self.align_r_to_p(mu_r)
        v_unique_input = feat_v - self.align_r_to_v(mu_r)

        u_p, mu_u_p, logvar_u_p = self.unique_extractor_p(p_unique_input)
        u_v, mu_u_v, logvar_u_v = self.unique_extractor_v(v_unique_input)

        synergy_input = u_p * u_v
        s, mu_s, logvar_s = self.synergy_extractor(synergy_input)

        feat_concat = self.fusion_layer(feat_p, feat_v)

        feat_final = self.pid_fusion_layer(u_p, u_v, s, fr_sampled, pid_weights)

        pred_p = self.head_p(feat_p)
        pred_v = self.head_v(feat_v)

        pred_f = self.head_fusion(feat_concat)

        pred_r = self.head_redundancy(fr_sampled)
        pred_u_p = self.head_unique_p(u_p)
        pred_u_v = self.head_unique_v(u_v)
        pred_s = self.head_synergy(s)

        feat_up_r = torch.cat([u_p, fr_sampled], dim=1)
        feat_uv_r = torch.cat([u_v, fr_sampled], dim=1)

        pred_up_r = self.head_up_r(feat_up_r)
        pred_uv_r = self.head_uv_r(feat_uv_r)

        pred_final = self.head_final(feat_final)

        return (
            pred_p, pred_v, pred_f, pred_r, pred_u_p, pred_u_v, pred_s, pred_up_r, pred_uv_r, pred_final,
            mu_r, u_p, u_v, s,
            fr1, fr2,
            mu_u_p, logvar_u_p, mu_u_v, logvar_u_v, mu_s, logvar_s, mu_r, logvar_r,
            feat_final, feat_concat
        )

    def get_embeddings(self, x_p, x_v):
        feat_p = self.pooling(self.encoder_p(x_p))
        feat_v = self.pooling(self.encoder_v(x_v))
        return feat_p, feat_v