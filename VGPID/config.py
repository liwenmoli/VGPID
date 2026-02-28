import torch
import os

from sympy import false


class Config:
    project_name = "GPID_Encoder_Experiment"

    seed = 0

    root_dir = os.path.dirname(os.path.abspath(__file__))

    CURRENT_TEST_LEVEL = 3

    TEST_DIR_MAP = {
        0: 'data',
        1: 'data/111',
        2: 'data/222',
        3: 'data/333'
    }
    data_path = os.path.join(root_dir, TEST_DIR_MAP[CURRENT_TEST_LEVEL])

    save_dir = os.path.join(root_dir, 'checkpoints')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    step_size = 1024
    batch_size = 64
    num_workers = 0

    input_dim = 1
    d_model = 16
    nhead = 2
    num_layers = 1
    dropout = 0.2

    num_classes = 9
    fusion_hidden_dim = 128

    fusion_type = 'concat'

    pid_fusion_type = 'concat'

    epochs = 40
    learning_rate = 0.0005
    weight_decay = 1e-4

    use_pid_momentum = False

    pid_momentum = 0.9

    initial_pid_weights = [0.25, 0.25, 0.25, 0.25]

    loss_weight_p = 0
    loss_weight_v = 0
    loss_weight_f = 0
    loss_weight_r_pred = 0
    loss_weight_u_pred = 0
    loss_weight_s_pred = 0

    loss_weight_final = 0

    loss_weight_up_r = 0
    loss_weight_uv_r = 0

    loss_weight_r_sim = 0.1
    loss_weight_kl = 0.01
    loss_weight_ortho = 0.1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def print_config(cls):
        print("\n" + "=" * 30)
        print(f"🔧 配置信息 ({cls.project_name})")
        print("=" * 30)
        print(f"Device       : {cls.device}")
        print(f"Fusion Type  : {cls.fusion_type}")
        print(f"PID Momentum : {cls.pid_momentum}")
        print(f"Batch Size   : {cls.batch_size}")
        print(f"Learning Rate: {cls.learning_rate}")
        print("=" * 30 + "\n")