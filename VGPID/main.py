import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import random

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))

try:
    from GPID.config import Config
    from GPID.dataset.dataset import dataProcessing, SensorDataset
    from GPID.models.model import MultimodalNetwork
    from GPID.models.modules import OrthogonalLoss
    from GPID.pid_solver import PIDNets_Adam_Optimizer, clustering, convert_data_to_distribution
    from GPID.utils.noise_generator import NoiseInjector
except ImportError:
    sys.path.append(os.path.join(current_dir, '..'))
    from GPID.config import Config
    from GPID.dataset.dataset import dataProcessing, SensorDataset
    from GPID.models.model import MultimodalNetwork
    from GPID.models.modules import OrthogonalLoss
    from GPID.pid_solver import PIDNets_Adam_Optimizer, clustering, convert_data_to_distribution

def seed_everything(seed=42):
    print(f"🔒 Setting Random Seed to {seed}...")
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_kl_loss(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

def calculate_pid_for_epoch(model, dataloader, device, pid_solver):
    model.eval()
    all_p_emb, all_v_emb, all_labels = [], [], []

    with torch.no_grad():
        for p, v, labels in dataloader:
            p, v = p.to(device), v.to(device)
            feat_p, feat_v = model.get_embeddings(p, v)
            all_p_emb.append(feat_p.cpu().numpy())
            all_v_emb.append(feat_v.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    p_emb = np.concatenate(all_p_emb, axis=0)
    v_emb = np.concatenate(all_v_emb, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    cluster_p = clustering(p_emb, pca=True, n_components=5, n_clusters=10)
    cluster_v = clustering(v_emb, pca=True, n_components=5, n_clusters=10)

    n_y_cats = Config.num_classes
    P_np = convert_data_to_distribution(cluster_p, cluster_v, labels, n_clusters_x=10, n_clusters_y=n_y_cats)

    P_torch = torch.from_numpy(P_np).float().to(device)
    try:
        measures = pid_solver(P_torch)
        u1 = max(0.0, measures.get('U1', 0.0))
        u2 = max(0.0, measures.get('U2', 0.0))
        r = max(0.0, measures.get('R', 0.0))
        s = max(0.0, measures.get('S', 0.0))
        total = u1 + u2 + r + s

        if total > 1e-9:
            return u1 / total, u2 / total, r / total, s / total
        else:
            print("    [Warning] PID total info is 0, using default weights.")
            return tuple(Config.initial_pid_weights)

    except Exception as e:
        print(f"    [Warning] PID Calc Error: {e}, using default weights.")
        return tuple(Config.initial_pid_weights)

def train_one_epoch(model, dataloader, criterion, optimizer, device, current_pid_weights, epoch_idx, noise_injector):
    model.train()
    total_loss = 0
    correct_final = 0
    total_samples = 0

    loss_stats = {
        'final': 0.0,
        'p': 0.0, 'v': 0.0, 'f': 0.0,
        'r_pred': 0.0, 'u_p_pred': 0.0, 'u_v_pred': 0.0, 's_pred': 0.0,
        'r_sim': 0.0,
        'kl': 0.0,
        'ortho_total': 0.0
    }

    if epoch_idx < 5:
        kl_weight_curr = 0.0
    else:
        progress = min(1.0, (epoch_idx - 5) / 10.0)
        kl_weight_curr = Config.loss_weight_kl * progress

    pbar = tqdm(dataloader, desc="Training", leave=True, mininterval=1.0, ncols=100)
    mse_criterion = nn.MSELoss()
    ortho_criterion = OrthogonalLoss()

    for p, v, labels in pbar:
        p, v, labels = p.to(device), v.to(device), labels.to(device)

        (pred_p, pred_v, pred_f, pred_r, pred_u_p, pred_u_v, pred_s, pred_up_r, pred_uv_r, pred_final,
         fr_final_mu, u_p, u_v, s,
         fr1, fr2,
         mu_u_p, logvar_u_p, mu_u_v, logvar_u_v,
         mu_s, logvar_s,
         mu_r, logvar_r,
         _, _) = model(p, v, pid_weights=current_pid_weights)

        loss_final = criterion(pred_final, labels)
        loss_p = criterion(pred_p, labels)
        loss_v = criterion(pred_v, labels)
        loss_f = criterion(pred_f, labels)
        loss_r_pred = criterion(pred_r, labels)
        loss_u_p_pred = criterion(pred_u_p, labels)
        loss_u_v_pred = criterion(pred_u_v, labels)
        loss_s_pred = criterion(pred_s, labels)
        loss_up_r = criterion(pred_up_r, labels)
        loss_uv_r = criterion(pred_uv_r, labels)

        loss_r_sim = mse_criterion(fr1, fr2)

        kl_u_p = compute_kl_loss(mu_u_p, logvar_u_p)
        kl_u_v = compute_kl_loss(mu_u_v, logvar_u_v)
        kl_s = compute_kl_loss(mu_s, logvar_s)
        kl_r = compute_kl_loss(mu_r, logvar_r)
        loss_kl = kl_u_p + kl_u_v + kl_s + kl_r

        l_o_r_up = ortho_criterion(fr_final_mu, mu_u_p)
        l_o_r_uv = ortho_criterion(fr_final_mu, mu_u_v)
        l_o_up_uv = ortho_criterion(mu_u_p, mu_u_v)
        l_o_s_up = ortho_criterion(mu_s, mu_u_p)
        l_o_s_uv = ortho_criterion(mu_s, mu_u_v)
        l_o_s_r = ortho_criterion(mu_s, fr_final_mu)

        loss_ortho_total = l_o_r_up + l_o_r_uv + l_o_up_uv + l_o_s_up + l_o_s_uv + l_o_s_r

        loss = (Config.loss_weight_final * loss_final) + \
               (Config.loss_weight_p * loss_p) + \
               (Config.loss_weight_v * loss_v) + \
               (Config.loss_weight_f * loss_f) + \
               (Config.loss_weight_r_pred * loss_r_pred) + \
               (Config.loss_weight_u_pred * (loss_u_p_pred + loss_u_v_pred)) + \
               (Config.loss_weight_s_pred * loss_s_pred) + \
               (Config.loss_weight_up_r * loss_up_r) + \
               (Config.loss_weight_uv_r * loss_uv_r) + \
               (Config.loss_weight_r_sim * loss_r_sim) + \
               (kl_weight_curr * loss_kl) + \
               (Config.loss_weight_ortho * loss_ortho_total)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(pred_final.data, 1)
        correct_final += (predicted == labels).sum().item()
        total_samples += labels.size(0)

        loss_stats['final'] += loss_final.item()
        loss_stats['p'] += loss_p.item()
        loss_stats['v'] += loss_v.item()
        loss_stats['f'] += loss_f.item()
        loss_stats['r_pred'] += loss_r_pred.item()
        loss_stats['u_p_pred'] += loss_u_p_pred.item()
        loss_stats['u_v_pred'] += loss_u_v_pred.item()
        loss_stats['s_pred'] += loss_s_pred.item()
        loss_stats['r_sim'] += loss_r_sim.item()
        loss_stats['kl'] += loss_kl.item()
        loss_stats['ortho_total'] += loss_ortho_total.item()

        current_acc = 100 * correct_final / total_samples
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{current_acc:.2f}%"})

    avg_stats = {k: v / len(dataloader) for k, v in loss_stats.items()}

    return total_loss / len(dataloader), 100 * correct_final / total_samples, avg_stats

def evaluate(model, dataloader, criterion, device, current_pid_weights, noise_injector, noise_mode='clean'):
    model.eval()
    correct_stats = {k: 0 for k in ['p', 'v', 'f', 'r', 'u_p', 'u_v', 's', 'up_r', 'uv_r', 'final']}
    total_samples = 0

    with torch.no_grad():
        for p, v, labels in dataloader:
            p, v, labels = p.to(device), v.to(device), labels.to(device)

            (pred_p, pred_v, pred_f, pred_r, pred_u_p, pred_u_v, pred_s, pred_up_r, pred_uv_r, pred_final,
             _, _, _, _,
             _, _,
             _, _, _, _, _, _, _, _,
             _, _) = model(p, v, pid_weights=current_pid_weights)

            preds_list = [pred_p, pred_v, pred_f, pred_r, pred_u_p, pred_u_v, pred_s, pred_up_r, pred_uv_r, pred_final]

            for k, pred in zip(correct_stats.keys(), preds_list):
                correct_stats[k] += (pred.argmax(1) == labels).sum().item()

            total_samples += labels.size(0)

    accs = {k: v / total_samples for k, v in correct_stats.items()}
    return 0.0, accs

def main():
    seed_everything(Config.seed)

    Config.print_config()
    device = Config.device

    print("📂 读取数据中...")
    try:
        Train_X, Train_Y, Val_X, Val_Y, Test_X, Test_Y = dataProcessing(Config.data_path, Config.step_size)
    except Exception as e:
        print(f"❌ 数据读取失败: {e}")
        return

    if len(Train_X) == 0:
        print("❌ 训练集为空")
        return

    train_loader = DataLoader(SensorDataset(Train_X, Train_Y), batch_size=Config.batch_size, shuffle=True)
    val_data = (Val_X, Val_Y) if len(Val_X) > 0 else (Test_X, Test_Y)
    val_loader = DataLoader(SensorDataset(val_data[0], val_data[1]), batch_size=Config.batch_size, shuffle=False)

    print(f"✅ 数据就绪: Train={len(Train_X)}, Val={len(val_data[0])}")

    momentum_status = f"{Config.pid_momentum}" if Config.use_pid_momentum else "Disabled(Fixed)"
    print(f"🏗️ 初始化模型 (PID Momentum: {momentum_status})...")
    model = MultimodalNetwork(Config).to(device)

    pid_solver = PIDNets_Adam_Optimizer(init_method='analytical', max_iter=1000).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.learning_rate, weight_decay=Config.weight_decay)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    global_pid_weights = Config.initial_pid_weights
    print(f"🔧 初始权重: {global_pid_weights}")

    print(f"🚀 开始训练 (Total Epochs: {Config.epochs})")
    best_acc = 0.0

    for epoch in range(Config.epochs):
        train_loss, train_acc, loss_details = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                                              global_pid_weights, epoch_idx=epoch)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        print(f"  [LR] Current Learning Rate: {current_lr:.6f}")

        _, accs = evaluate(model, val_loader, criterion, device, global_pid_weights)

        if Config.use_pid_momentum:
            new_u1, new_u2, new_r, new_s = calculate_pid_for_epoch(model, val_loader, device, pid_solver)
            new_weights_values = [new_u1, new_u2, new_s, new_r]

            alpha = Config.pid_momentum
            updated_weights = []
            for old_w, new_w in zip(global_pid_weights, new_weights_values):
                updated_weights.append(alpha * old_w + (1 - alpha) * new_w)

            w_sum = sum(updated_weights)
            if w_sum > 1e-9:
                global_pid_weights = [w / w_sum for w in updated_weights]
            else:
                global_pid_weights = Config.initial_pid_weights
        else:
            pass

        print(f"\nEpoch [{epoch + 1}/{Config.epochs}]")

        print(f"  [Acc] Final: {accs['final'] * 100:.2f}% | Concat: {accs['f'] * 100:.2f}%")
        print(f"        E1(P): {accs['p'] * 100:.2f}% | E2(V): {accs['v'] * 100:.2f}%")
        print(
            f"        Up: {accs['u_p'] * 100:.2f}% | Uv: {accs['u_v'] * 100:.2f}% | S: {accs['s'] * 100:.2f}% | R: {accs['r'] * 100:.2f}%")
        print(
            f"  [Denoise] P: {accs['p'] * 100:.2f}% vs Up+R: {accs['up_r'] * 100:.2f}% | V: {accs['v'] * 100:.2f}% vs Uv+R: {accs['uv_r'] * 100:.2f}%")

        if accs['f'] > best_acc and accs['f'] < 0.45:
            best_acc = accs['f']
            torch.save(model.state_dict(), os.path.join(Config.save_dir, 'B-5.pth'))
            print(f"    🌟 New Baseline Best Saved! ({best_acc * 100:.2f}%)", flush=True)

    print("\n🏁 训练结束！")

if __name__ == "__main__":
    main()