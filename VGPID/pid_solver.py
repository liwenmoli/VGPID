import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA

NATS_TO_BITS = 1 / np.log(2)

class PIDNets_Adam_Optimizer(nn.Module):
    def __init__(self, max_iter=2000, lr=0.1, tol=1e-5, eps=1e-12, init_method='analytical', max_sinkhorn_iter=10):
        super().__init__()
        self.max_iter, self.lr, self.tol = max_iter, lr, tol
        self.init_method, self.max_sinkhorn_iter = init_method, max_sinkhorn_iter
        self.eps = eps
        self.NATS_TO_BITS = torch.tensor(NATS_TO_BITS, dtype=torch.float32)

    def _solve_q_pytorch(self, P: torch.Tensor) -> torch.Tensor:
        P_x1y = P.sum(dim=1, keepdim=True);
        P_x2y = P.sum(dim=0, keepdim=True)
        P_y = P.sum(dim=(0, 1), keepdim=True)
        Q = (P_x1y * P_x2y) / (P_y + self.eps)
        return Q / (Q.sum() + self.eps)

    def _mi_pytorch(self, P_joint: torch.Tensor) -> torch.Tensor:
        P_joint = P_joint / (P_joint.sum() + self.eps)
        margin_a = P_joint.sum(dim=1, keepdim=True);
        margin_b = P_joint.sum(dim=0, keepdim=True)
        log_P_joint = (P_joint + self.eps).log();
        log_margin_a = (margin_a + self.eps).log()
        log_margin_b = (margin_b + self.eps).log()
        mi_terms = P_joint * (log_P_joint - log_margin_a - log_margin_b)
        return mi_terms.sum() * self.NATS_TO_BITS.to(P_joint.device)

    def _coi_pytorch(self, P: torch.Tensor) -> torch.Tensor:
        mi_y_x1 = self._mi_pytorch(P.sum(dim=1));
        mi_y_x2 = self._mi_pytorch(P.sum(dim=0))
        P_y_x1x2 = P.permute(2, 0, 1).reshape(P.shape[2], -1)
        mi_y_x1x2 = self._mi_pytorch(P_y_x1x2)
        return mi_y_x1 + mi_y_x2 - mi_y_x1x2

    def _cmi_pytorch(self, P: torch.Tensor, cond_on_dim: int) -> torch.Tensor:
        cmi = torch.tensor(0.0, device=P.device, dtype=torch.float32)
        p_norm = P / (P.sum() + self.eps)
        if cond_on_dim == 1:
            p_x2 = p_norm.sum(dim=(0, 2))
            for x2_idx in range(P.shape[1]):
                if p_x2[x2_idx] > self.eps: cmi += p_x2[x2_idx] * self._mi_pytorch(p_norm[:, x2_idx, :].T)
        elif cond_on_dim == 0:
            p_x1 = p_norm.sum(dim=(1, 2))
            for x1_idx in range(P.shape[0]):
                if p_x1[x1_idx] > self.eps: cmi += p_x1[x1_idx] * self._mi_pytorch(p_norm[x1_idx, :, :].T)
        return cmi

    def _conditional_entropy(self, Q: torch.Tensor) -> torch.Tensor:
        Q_x1x2 = Q.sum(dim=2, keepdim=True);
        Q_y_given_x1x2 = Q / (Q_x1x2 + self.eps)
        log_Q_y_given_x1x2 = (Q_y_given_x1x2 + self.eps).log()
        return -torch.sum(Q * log_Q_y_given_x1x2)

    def _sinkhorn_projection(self, Q, P_x1y, P_x2y):
        Q_proj = Q.clone()
        for _ in range(self.max_sinkhorn_iter):
            Q_proj = Q_proj * (P_x2y / (Q_proj.sum(dim=0) + self.eps)).unsqueeze(0)
            Q_proj = Q_proj * (P_x1y / (Q_proj.sum(dim=1) + self.eps)).unsqueeze(1)
        return Q_proj / (Q_proj.sum() + self.eps)

    def forward(self, P):
        P = P / (P.sum() + self.eps);
        P_x1y = P.sum(dim=1);
        P_x2y = P.sum(dim=0)
        if self.init_method == 'analytical':
            q_init = self._solve_q_pytorch(P)
        else:
            q_init = torch.ones_like(P) / P.numel()
        logits = (q_init.clamp(min=self.eps)).log().clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([logits], lr=self.lr)
        q_old = q_init
        for i in range(self.max_iter):
            optimizer.zero_grad()
            q_curr = F.softmax(logits.flatten(), dim=0).reshape_as(P)
            q_proj = self._sinkhorn_projection(q_curr, P_x1y, P_x2y)
            with torch.no_grad():
                change = torch.max(torch.abs(q_proj - q_old))
                if change < self.tol and i > 1: break
                q_old = q_proj.clone()
            loss = -self._conditional_entropy(q_proj)
            loss.backward();
            optimizer.step()
        with torch.no_grad():
            q_star_unproj = F.softmax(logits.flatten(), dim=0).reshape_as(P)
            q_star = self._sinkhorn_projection(q_star_unproj, P_x1y, P_x2y)

        mi_p = self._mi_pytorch(P.permute(2, 0, 1).reshape(P.shape[2], -1))
        mi_q = self._mi_pytorch(q_star.permute(2, 0, 1).reshape(q_star.shape[2], -1))

        results = {'R': self._coi_pytorch(q_star), 'U1': self._cmi_pytorch(q_star, 1),
                   'U2': self._cmi_pytorch(q_star, 0), 'S': mi_p - mi_q}
        return results

def clustering(X, pca=True, n_clusters=20, n_components=5):
    X = np.nan_to_num(X)
    if len(X.shape) > 2: X = X.reshape(X.shape[0], -1)
    if pca:
        X = normalize(X)
        try:
            X = PCA(n_components=n_components, random_state=42).fit_transform(X)
        except:
            pass
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(X)
    return kmeans.labels_

def convert_data_to_distribution(x1_d, x2_d, y_d, n_clusters_x, n_clusters_y):
    joint_dist = np.zeros((n_clusters_x, n_clusters_x, n_clusters_y))
    try:
        np.add.at(joint_dist, (x1_d, x2_d, y_d), 1)
    except IndexError:
        pass
    return joint_dist / (joint_dist.sum() + 1e-12)