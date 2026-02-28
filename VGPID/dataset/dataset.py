import os
import re
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

def dataProcessing(file_path, step_size=1024):

    # -------- ① 按后缀区分 train / val / test --------
    all_files = os.listdir(file_path)
    train_files = [f for f in all_files if f.endswith("-train.csv")]
    val_files   = [f for f in all_files if f.endswith("-val.csv")]
    test_files  = [f for f in all_files if f.endswith("-test.csv")]

    print(f"Train files: {len(train_files)}, Val files: {len(val_files)}, Test files: {len(test_files)}")

    # -------- ② 文件读取 --------
    def capture(path, filenames, start_row=0, end_row=None):
        pressure_data, vibration_data = {}, {}
        for filename in tqdm(filenames):
            file_path = os.path.join(path, filename)
            max_rows = None
            if end_row is not None:
                max_rows = end_row - start_row
            try:
                file = np.genfromtxt(file_path, delimiter=",", dtype=float,skip_header=start_row, max_rows=max_rows)
            except Exception as e:
                print(f"Error reading {filename}: {e}")
                continue

            pressure = file[:, 0:1]
            vibration = file[:, 1:2]

            pressure_data[filename] = pressure
            vibration_data[filename] = vibration
        return pressure_data, vibration_data

    # -------- ③ 切片函数（不再按 80/20，而是根据文件归属分配） --------
    def slice_by_file(pressure_data, vibration_data):
        Data_P, Data_V, Labels = [], [], []

        for key in tqdm(pressure_data.keys()):
            p = pressure_data[key]
            v = vibration_data[key]

            # 提取故障类别
            match = re.search(r'电流-([A-Z+]+)-S', key)
            key_part = match.group(1) if match else 'UNKNOWN'
            key_mapping = {
                'A': 0, 'C': 1, 'G': 2, 'N': 3, 'B': 4,
                'B+G': 5, 'H': 6, 'H+N': 7, 'E': 8
            }
            class_num = key_mapping.get(key_part, -1)

            length = p.shape[0]
            num_segments = length // step_size
            start = 0

            for _ in range(num_segments):
                p_seg = p[start:start + step_size]
                v_seg = v[start:start + step_size]

                if p_seg.shape[0] == step_size:
                    Data_P.append(p_seg)
                    Data_V.append(v_seg)
                    Labels.append(class_num)

                start += step_size

        return np.array(Data_P), np.array(Data_V), np.array(Labels)

    def standardize_with_train(Train, Val, Test):
        N, L, C = Train.shape

        Train_2d = Train.reshape(-1, C)
        Val_2d = Val.reshape(-1, C)
        Test_2d = Test.reshape(-1, C)

        scaler = StandardScaler().fit(Train_2d)

        Train_2d = scaler.transform(Train_2d)
        Val_2d = scaler.transform(Val_2d)
        Test_2d = scaler.transform(Test_2d)

        return (Train_2d.reshape(N, L, C),Val_2d.reshape(Val.shape[0], L, C),Test_2d.reshape(Test.shape[0], L, C))

    # -------- ④ 分别处理 train / val / test --------
    train_P_raw, train_V_raw = capture(file_path, train_files,end_row=614400)
    val_P_raw,   val_V_raw   = capture(file_path, val_files,end_row=204800)
    test_P_raw,  test_V_raw  = capture(file_path, test_files,end_row=204800)

    Train_P, Train_V, Train_Y = slice_by_file(train_P_raw, train_V_raw)
    Val_P,   Val_V,   Val_Y   = slice_by_file(val_P_raw, val_V_raw)
    Test_P,  Test_V,  Test_Y  = slice_by_file(test_P_raw, test_V_raw)

    Train_P_std,Val_P_std,Test_P_std = standardize_with_train(Train_P, Val_P, Test_P)
    Train_V_std,Val_V_std,Test_V_std = standardize_with_train(Train_V, Val_V, Test_V)

    Train_X=np.concatenate((Train_P_std,Train_V_std),axis=2)
    Val_X=np.concatenate((Val_P_std,Val_V_std),axis=2)
    Test_X=np.concatenate((Test_P_std,Test_V_std),axis=2)

    idx = np.random.permutation(Train_X.shape[0])
    Train_X = Train_X[idx]
    Train_Y = Train_Y[idx]
    idx1 = np.random.permutation(Val_X.shape[0])
    Val_X = Val_X[idx1]
    Val_Y = Val_Y[idx1]
    idx2 = np.random.permutation(Test_X.shape[0])
    Test_X = Test_X[idx2]
    Test_Y = Test_Y[idx2]

    return Train_X , Train_Y, Val_X, Val_Y, Test_X, Test_Y

class SensorDataset(Dataset):

    def __init__(self, X, Y, transform=None):
        self.P = torch.tensor(X[:,:,0:1], dtype=torch.float32)
        self.V = torch.tensor(X[:,:,1:2], dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, idx):
        pre = self.P[idx]
        vib = self.V[idx]
        y = self.Y[idx]

        if self.transform is not None:
            pre, vib = self.transform(pre, vib)

        return pre, vib, y


