import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.nn import functional as F
from scipy import signal, ndimage
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
import pandas as pd
import os
import sys
import warnings
from tqdm import tqdm
import glob
import argparse
import statsmodels.api as sm
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt

import nibabel as nib
from nilearn.maskers import NiftiLabelsMasker
from nilearn import plotting

plt.rcParams["font.family"] = ["Arial",  "sans-serif"]
plt.rcParams['font.sans-serif'] = ['Arial',  'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')
os.environ['FSLOUTPUTTYPE'] = 'NIFTI'
os.environ['OMP_NUM_THREADS'] = '4'

# ====================== 1. Path & Hyperparameter Configuration ========================
BASE_PATH = "/media/wzx/data/data/alcoholrest"
SESSION1_PATH = os.path.join(BASE_PATH, "FunImg")
SESSION2_PATH = os.path.join(BASE_PATH, "S2_FunImg")
T1_PATH = os.path.join(BASE_PATH, "T1Img")

ORIGINAL_SHAPE = (64, 64, 35, 195)
MNI_TARGET_SHAPE = (91, 109, 91)
T = 195
TR = 3.0
FS = 1.0 / TR
SMOOTH_FWHM = 6.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 2
EPOCHS = 1000
LR = 1e-4
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
PATIENCE = 950

SAVE_DIR = "./fmri_conformer_aal_mni"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "preprocessed"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "models"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "results"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "visualizations"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "statistics"), exist_ok=True)

# Preprocessing visualization folder
PREPROC_VIS_DIR = os.path.join(SAVE_DIR, "visualizations", "preproc_vis")
os.makedirs(PREPROC_VIS_DIR, exist_ok=True)


def plot_mid_slice(data_4d, affine, save_name):
    """输出3D脑图（正交视图 + 玻璃脑图）"""
    # 提取3D数据（取第一个时间点）
    if data_4d.ndim == 4:
        data_3d = data_4d[:, :, :, 0]
    else:
        data_3d = data_4d

    # 创建 NIfTI 图像
    img = nib.Nifti1Image(data_3d.astype(np.float32), affine)

    # 1. 正交视图（三视图合一）
    fig = plt.figure(figsize=(12, 10))
    plotting.plot_img(img, display_mode='ortho', cmap='cold_hot',
                      colorbar=True, draw_cross=True,
                      title=f'{save_name} - Ortho View')
    out_path = os.path.join(PREPROC_VIS_DIR, f"{save_name}_ortho.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

    # 2. 玻璃脑图（透明脑图）
    fig2 = plt.figure(figsize=(10, 8))
    plotting.plot_glass_brain(img, display_mode='ortho', colorbar=True,
                              plot_abs=False, title=f'{save_name} - Glass Brain')
    out_path2 = os.path.join(PREPROC_VIS_DIR, f"{save_name}_glass.png")
    plt.savefig(out_path2, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved 3D visualizations: {save_name}")
# Load AAL3 template
AAL3_PATH = "/usr/local/matlabtoolbox/spm12/toolbox/AAL3/AAL3v1.nii"
aal3_img = nib.load(AAL3_PATH)
masker = NiftiLabelsMasker(labels_img=aal3_img, standardize=False)
aal_data = aal3_img.get_fdata()
roi_nums = np.unique(aal_data)
N_REGIONS = int(len(roi_nums[roi_nums>0]))
print(f"AAL3v1 total ROI count: {N_REGIONS}")

# Save AAL mask figure
aal_3d = aal3_img.get_fdata()
midz_aal = aal_3d.shape[2] // 2
plt.figure(figsize=(6,5))
plt.imshow(aal_3d[:,:,midz_aal], cmap="jet")
plt.axis("off")
plt.savefig(os.path.join(PREPROC_VIS_DIR, "AAL3v1_mask.png"), dpi=250, bbox_inches="tight")
plt.close()

# ====================== 2. Data Loading & Preprocessing Functions ========================
def get_subject_ids(max_subjects=None):
    """Get shared subject IDs existing in both session1 and session2"""
    session1_subs = [os.path.basename(d).replace("sbj", "") for d in glob.glob(os.path.join(SESSION1_PATH, "sbj*"))
                     if os.path.isdir(d)]
    session2_subs = [os.path.basename(d).replace("sbj", "") for d in glob.glob(os.path.join(SESSION2_PATH, "sbj*"))
                     if os.path.isdir(d)]
    common_subs = sorted(list(set(session1_subs) & set(session2_subs)))
    default_limit = 10
    if max_subjects is not None:
        common_subs = common_subs[:max_subjects]
    else:
        common_subs = common_subs[:default_limit]
    print(f"Valid subject count: {len(common_subs)}")
    return common_subs

def anonymize_nifti_header(header):
    """Remove private info from NIfTI header"""
    new_header = header.copy()
    if 'descrip' in new_header:
        new_header['descrip'] = b'Anonymous'
    if 'aux_file' in new_header:
        new_header['aux_file'] = b''
    if 'fname' in new_header:
        new_header['fname'] = b''
    if 'qform_code' in new_header:
        new_header['qform_code'] = 0
    if 'sform_code' in new_header:
        new_header['sform_code'] = 0
    if hasattr(new_header, 'extensions'):
        new_header.extensions = []
    return new_header

def load_fmri_data(subject_id, session_path):
    """Load raw 4D fMRI data of single subject"""
    nii_files = glob.glob(os.path.join(session_path, f"sbj{subject_id}", f"sbj{subject_id}.nii"))
    if not nii_files:
        nii_files = glob.glob(os.path.join(session_path, f"sbj{subject_id}", "*.nii"))
    if not nii_files:
        raise FileNotFoundError(f"Missing NIfTI for subject {subject_id}")
    img = nib.load(nii_files[0])
    anonymized_header = anonymize_nifti_header(img.header)
    img = nib.Nifti1Image(img.get_fdata(dtype=np.float32), img.affine, anonymized_header)
    data = img.get_fdata(dtype=np.float32)
    if data.ndim != 4:
        raise ValueError(f"Invalid fMRI dimension: {data.ndim}, expected 4D")
    if data.shape[-1] != T:
        print(f"Warning: subject {subject_id} original time length {data.shape[-1]}, adjust to {T}")
        if data.shape[-1] > T:
            data = data[..., :T]
        else:
            pad_width = [(0, 0)] * 3 + [(0, T - data.shape[-1])]
            data = np.pad(data, pad_width, mode='edge')
    print(f"\nLoad subject {subject_id} {os.path.basename(session_path)} : shape={data.shape}")
    return data, img.affine, img.header

def load_t1_image(subject_id):
    """Load T1 structural image, fallback to MNI template when missing"""
    try:
        t1_files = glob.glob(os.path.join(T1_PATH, f"sbj{subject_id}", "*.nii"))
        if not t1_files:
            raise FileNotFoundError("No T1 found")
        t1_img = nib.load(t1_files[0])
        anonymized_header = anonymize_nifti_header(t1_img.header)
        t1_img = nib.Nifti1Image(t1_img.get_fdata(), t1_img.affine, anonymized_header)
        t1_data = t1_img.get_fdata()
        bias_field = ndimage.median_filter(t1_data, size=(5, 5, 5))
        t1_corrected = t1_data / np.clip(bias_field, 1e-6, None)
        t1_corrected = np.clip(t1_corrected, 0, np.percentile(t1_corrected, 99.5))
        t1_normalized = (t1_corrected - np.mean(t1_corrected)) / (np.std(t1_corrected) + 1e-8)
        return nib.Nifti1Image(t1_normalized, t1_img.affine, t1_img.header)
    except Exception as e:
        print(f"Subject {subject_id} T1 load error:{e}, replace with MNI template")
        from nilearn.datasets import load_mni152_template
        return load_mni152_template()

def slice_time_correction(fmri_data, affine, tr=TR, subj_id="", session_tag=""):
    """Slice timing correction + output figure only"""
    print("Start slice timing correction...")
    x, y, z, t = fmri_data.shape
    n_slices = z
    slice_times = np.zeros(n_slices)
    even_slices = np.arange(0, n_slices, 2)
    odd_slices = np.arange(1, n_slices, 2)
    slice_times[even_slices] = np.linspace(0, tr / 2, len(even_slices), endpoint=False)
    slice_times[odd_slices] = np.linspace(tr / 2, tr, len(odd_slices), endpoint=False)
    time_points = np.arange(0, t * tr, tr)
    corrected_data = np.zeros_like(fmri_data)
    chunk_size = 16000
    for slice_idx in range(n_slices):
        slice_data = fmri_data[:, :, slice_idx, :]
        flat_slice = slice_data.reshape(-1, t)
        for voxel in range(flat_slice.shape[0]):
            ts = flat_slice[voxel, :]
            f = interp1d(time_points + slice_times[slice_idx], ts, kind='cubic', bounds_error=False, fill_value='extrapolate')
            flat_slice[voxel, :] = f(time_points)
        corrected_data[:, :, slice_idx, :] = flat_slice.reshape(x, y, t)
    plot_mid_slice(corrected_data, affine, f"sbj{subj_id}_{session_tag}_slice_time_corr")
    return corrected_data, affine

def motion_correction(fmri_data, affine, subj_id="", session_tag=""):
    """Motion realignment + output figure only"""
    print("Start motion correction...")
    from nilearn.image import resample_to_img, index_img, mean_img
    fmri_img = nib.Nifti1Image(fmri_data, affine)
    ref_img = mean_img(fmri_img)
    corrected_data = []
    for t in tqdm(range(fmri_data.shape[-1]), desc="Motion align", mininterval=5, maxinterval=10, bar_format='{l_bar}{bar:10}{r_bar}'):
        curr_img = index_img(fmri_img, t)
        reg_img = resample_to_img(curr_img, ref_img, interpolation='linear')
        corrected_data.append(reg_img.get_fdata())
    corrected_data = np.stack(corrected_data, axis=-1)
    plot_mid_slice(corrected_data, affine, f"sbj{subj_id}_{session_tag}_motion_corr")
    return corrected_data, affine

def mni_normalization(fmri_data, affine, t1_img, subject_id, session_tag):
    """Spatial normalization to 2mm MNI space"""
    print(f"Start MNI normalization(2mm) {session_tag}")
    from nilearn.image import resample_img, resample_to_img
    from nilearn.datasets import load_mni152_template
    mni_template = load_mni152_template()
    t1_mni_path = os.path.join(SAVE_DIR, "preprocessed", f"sbj{subject_id}_t1_mni.nii.gz")
    if os.path.exists(t1_mni_path):
        t1_mni = nib.load(t1_mni_path)
    else:
        t1_mni = resample_to_img(t1_img, mni_template, interpolation='linear')
        nib.save(t1_mni, t1_mni_path)
    target_affine = np.array([
        [-2.0, 0.0, 0.0, 90.0],
        [0.0, 2.0, 0.0, -126.0],
        [0.0, 0.0, 2.0, -72.0],
        [0.0, 0.0, 0.0, 1.0]
    ])
    fmri_img = nib.Nifti1Image(fmri_data, affine)
    fmri_t1_aligned = resample_to_img(fmri_img, t1_mni, interpolation='linear')
    fmri_mni = resample_img(fmri_t1_aligned, target_affine=target_affine, target_shape=MNI_TARGET_SHAPE, interpolation='linear')
    save_path = os.path.join(SAVE_DIR, "preprocessed", f"sbj{subject_id}_{session_tag}_mni.nii.gz")
    nib.save(fmri_mni, save_path)
    mni_4d = fmri_mni.get_fdata()
    plot_mid_slice(mni_4d, fmri_mni.affine, f"sbj{subject_id}_{session_tag}_mni_norm")
    return mni_4d, fmri_mni.affine

def preprocess_single_subject(subject_id):
    """Full preprocessing pipeline for single subject"""
    cache_path = os.path.join(SAVE_DIR, "preprocessed", f"sbj{subject_id}_features.npz")
    if os.path.exists(cache_path):
        print(f"Load cached feature: {cache_path}")
        data = np.load(cache_path)
        return data['s1_feat'], data['s2_feat']
    try:
        # 添加路径检查
        s1_subj_path = os.path.join(SESSION1_PATH, f"sbj{subject_id}")
        s2_subj_path = os.path.join(SESSION2_PATH, f"sbj{subject_id}")

        print(f"  Checking session1 path: {s1_subj_path}")
        print(f"  Checking session2 path: {s2_subj_path}")

        if not os.path.exists(s1_subj_path):
            raise FileNotFoundError(f"Session1 path not found: {s1_subj_path}")
        if not os.path.exists(s2_subj_path):
            raise FileNotFoundError(f"Session2 path not found: {s2_subj_path}")

        t1_img = load_t1_image(subject_id)
        # Session 1 pipeline
        s1_data, s1_affine, _ = load_fmri_data(subject_id, SESSION1_PATH)
        s1_data, s1_affine = slice_time_correction(s1_data, s1_affine, subj_id=subject_id, session_tag="session1")
        s1_data, s1_affine = motion_correction(s1_data, s1_affine, subj_id=subject_id, session_tag="session1")
        sigma = SMOOTH_FWHM / (2 * np.sqrt(2 * np.log(2)))
        s1_data = ndimage.gaussian_filter(s1_data, sigma=(sigma, sigma, sigma, 0))
        plot_mid_slice(s1_data, s1_affine, f"sbj{subject_id}_session1_smooth")
        s1_mni_data, s1_mni_affine = mni_normalization(s1_data, s1_affine, t1_img, subject_id, "session1")
        # Session 2 pipeline
        s2_data, s2_affine, _ = load_fmri_data(subject_id, SESSION2_PATH)
        s2_data, s2_affine = slice_time_correction(s2_data, s2_affine, subj_id=subject_id, session_tag="session2")
        s2_data, s2_affine = motion_correction(s2_data, s2_affine, subj_id=subject_id, session_tag="session2")
        s2_data = ndimage.gaussian_filter(s2_data, sigma=(sigma, sigma, sigma, 0))
        plot_mid_slice(s2_data, s2_affine, f"sbj{subject_id}_session2_smooth")
        s2_mni_data, s2_mni_affine = mni_normalization(s2_data, s2_affine, t1_img, subject_id, "session2")

        def extract_aal_features(data, affine):

            # 确保数据格式正确

            print(f'data.nim: {data.ndim}')
            print(f'data.shape: {data.shape}')
            if data.ndim == 4:
                # (x, y, z, t) -> (t, x, y, z)
                data_txyz = data.transpose(3, 0, 1, 2)
            else:
                raise ValueError(f"Unexpected data shape: {data.shape}")

            #data_txyz = data.transpose(3, 0, 1, 2)
            print(f'data_txyz.shape: {data_txyz.shape}')
            #print(f'masker.shape: {masker.}')
            img_4d = nib.Nifti1Image(data_txyz.astype(np.float32), affine)

            try:
                roi_timeseries = masker.fit_transform(img_4d)
            except Exception as e:
                print(f"错误: {e}")
                sys.exit(1)  # 退出程序，1表示错误退

            feat = roi_timeseries.T
            scaler = StandardScaler()
            feat_norm = scaler.fit_transform(feat)
            return feat_norm
        s1_feat = extract_aal_features(s1_mni_data, s1_mni_affine)
        s2_feat = extract_aal_features(s2_mni_data, s2_mni_affine)

        # 验证特征维度
        print(f"  Session1 feature shape: {s1_feat.shape}")
        print(f"  Session2 feature shape: {s2_feat.shape}")

        np.savez(cache_path, s1_feat=s1_feat, s2_feat=s2_feat)
        return s1_feat, s2_feat
    except Exception as e:
        print(f"Preprocess failed for sbj{subject_id}:{e}")
        with open(os.path.join(SAVE_DIR, "preprocess_error.log"), "a") as f:
            f.write(f"sbj{subject_id}: {str(e)}\n")
        return None, None

# ====================== 3. Conformer Network Definition ========================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=T, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(2)
        self.residual_adapt = nn.Conv1d(in_channels, out_channels, 1, 1, 0) if in_channels != out_channels else None
    def forward(self, x):
        residual = self.residual_adapt(x) if self.residual_adapt else x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x += residual
        x = self.relu(x)
        x = self.pool(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.q_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        q = self.q_linear(q).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        k = self.k_linear(k).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        v = self.v_linear(v).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (np.sqrt(self.d_k) + 1e-8)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.n_head * self.d_k)
        output = self.out(output)
        return output

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_head, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        attn_out = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x

class AAL_Conformer(nn.Module):
    def __init__(self, in_channels=N_REGIONS, n_classes=2, d_model=64, n_head=4, n_layers=3):
        super().__init__()
        self.conv_blocks = nn.Sequential(ConvBlock(in_channels, d_model // 2), ConvBlock(d_model // 2, d_model))
        self.time_reduce = T // 4
        self.pos_encoding = PositionalEncoding(d_model, max_len=self.time_reduce)
        self.transformer_encoder = nn.Sequential(*[TransformerBlock(d_model, n_head) for _ in range(n_layers)])
        self.fc = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(d_model, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))
    def forward(self, x, return_features=False):
        x = self.conv_blocks(x)
        x = x.permute(2, 0, 1)
        x = self.pos_encoding(x)
        x = x.permute(1, 0, 2)
        x = self.transformer_encoder(x)
        x = x.permute(0, 2, 1)
        if return_features:
            features = self.fc[0](x).squeeze()
            return features
        out = self.fc(x)
        return F.log_softmax(out, dim=1)

# ====================== 4. Dataset & Data Split ========================
class AAL_FMRI_Dataset(Dataset):
    def __init__(self, features, labels, subject_ids):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.subject_ids = subject_ids
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.subject_ids[idx]

def prepare_dataset(subject_ids, force_preprocess=False):
    data_path = os.path.join(SAVE_DIR, "preprocessed", "aal_fmri_conformer_data.npz")
    print("data_path", data_path)

    if os.path.exists(data_path) and not force_preprocess:
        print(f"Load dataset cache: {data_path}")
        data = np.load(data_path)
        return data['features'], data['labels'], data['subject_ids']

    # 添加调试信息
    print(f"Received subject_ids: {subject_ids}")
    print(f"Number of subjects to process: {len(subject_ids)}")

    all_features = []
    all_labels = []
    all_subject_ids = []
    for sub_id in tqdm(subject_ids, desc="Batch preprocessing subjects"):
        print(f"\nProcessing subject: {sub_id}")  # 添加这行
        s1_feat, s2_feat = preprocess_single_subject(sub_id)
        if s1_feat is not None and s2_feat is not None:
            print(f"  Success: {sub_id}")  # 添加这行
            all_features.append(s1_feat)
            all_features.append(s2_feat)
            all_labels.append(0)
            all_labels.append(1)
            all_subject_ids.append(sub_id)
            all_subject_ids.append(sub_id)
        else:
            print(f"  Failed: {sub_id}")  # 添加这行
    if not all_features:
        print("ERROR: No valid subject data found!")
        print("Please check:")
        print(f"1. Session1 path: {SESSION1_PATH}")
        print(f"2. Session2 path: {SESSION2_PATH}")
        print(f"3. T1 path: {T1_PATH}")
        print(f"4. Subject IDs: {subject_ids}")
        raise ValueError("No valid subject data")
    all_features = np.array(all_features)
    all_labels = np.array(all_labels)
    all_subject_ids = np.array(all_subject_ids)
    plot_feature_distribution(all_features, all_labels)
    run_descriptive_statistics(all_features, all_labels, all_subject_ids)
    run_pairwise_t_tests(all_features, all_subject_ids)
    np.savez(data_path, features=all_features, labels=all_labels, subject_ids=all_subject_ids)
    return all_features, all_labels, all_subject_ids

def split_dataset_with_paired_design(features, labels, subject_ids, val_split=VAL_SPLIT, test_split=TEST_SPLIT):
    unique_subjects = np.unique(subject_ids)
    print("All subject IDs:", unique_subjects)
    train_val_subjects, test_subjects = train_test_split(unique_subjects, test_size=test_split, random_state=42)
    train_subjects, val_subjects = train_test_split(train_val_subjects, test_size=val_split / (1 - test_split), random_state=42)
    train_mask = np.isin(subject_ids, train_subjects)
    val_mask = np.isin(subject_ids, val_subjects)
    test_mask = np.isin(subject_ids, test_subjects)
    train_features, train_labels = features[train_mask], labels[train_mask]
    val_features, val_labels = features[val_mask], labels[val_mask]
    test_features, test_labels = features[test_mask], labels[test_mask]
    print(train_features.shape)
    print(f"Train: {len(train_features)} samples({len(train_subjects)} subjects)")
    print(f"Val: {len(val_features)} samples({len(val_subjects)} subjects)")
    print(f"Test: {len(test_features)} samples({len(test_subjects)} subjects)")
    return (train_features, train_labels), (val_features, val_labels), (test_features, test_labels)

# ====================== 5. Train, Evaluation & Statistical Analysis ========================
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=EPOCHS, patience=PATIENCE):
    model.to(DEVICE)
    best_val_acc = 0.0
    best_model = None
    counter = 0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_preds = []
        train_true = []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            features, labels, _ = batch
            features, labels = features.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * features.size(0)
            preds = torch.argmax(outputs, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_true.extend(labels.cpu().numpy())
        train_loss /= len(train_loader.dataset)
        train_acc = accuracy_score(train_true, train_preds)
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_true = []
        with torch.no_grad():
            for batch in val_loader:
                features, labels, _ = batch
                features, labels = features.to(DEVICE), labels.to(DEVICE)
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * features.size(0)
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(labels.cpu().numpy())
        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(val_true, val_preds)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model.state_dict()
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stop at epoch {epoch + 1}")
                break
    model.load_state_dict(best_model)
    plot_training_curves(train_losses, val_losses, train_accs, val_accs)
    return model

def evaluate_model(model, test_loader):
    model.to(DEVICE)
    model.eval()
    test_preds = []
    test_true = []
    test_probs = []
    with torch.no_grad():
        for batch in test_loader:
            features, labels, _ = batch
            features, labels = features.to(DEVICE), labels.to(DEVICE)
            outputs = model(features)
            preds = torch.argmax(outputs, dim=1)
            probs = torch.exp(outputs)[:, 1]
            test_preds.extend(preds.cpu().numpy())
            test_true.extend(labels.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
    accuracy = accuracy_score(test_true, test_preds)
    cm = confusion_matrix(test_true, test_preds)
    report = classification_report(test_true, test_preds)
    auc = roc_auc_score(test_true, test_probs)
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(report)
    plot_confusion_matrix(test_true, test_preds)
    results_path = os.path.join(SAVE_DIR, "results", "evaluation_results.txt")
    with open(results_path, "w") as f:
        f.write(f"Test Accuracy: {accuracy:.4f}\n")
        f.write(f"ROC-AUC: {auc:.4f}\n")
        f.write("Confusion Matrix:\n")
        f.write(str(cm) + "\n")
        f.write("Classification Report:\n")
        f.write(report)
    run_permutation_test(model, test_loader, test_true, n_permutations=1000)
    return accuracy, auc, cm, report

def run_descriptive_statistics(features, labels, subject_ids):
    print("Calculating descriptive statistics...")
    stats_df = pd.DataFrame()
    for region_id in range(N_REGIONS):
        region_name = f"ROI_{region_id+1}"
        s1_data = features[labels == 0, region_id, :].flatten()
        s2_data = features[labels == 1, region_id, :].flatten()
        new_row = pd.DataFrame([{
            "ROI_ID": region_id + 1,
            "Region": region_name,
            "S1_Mean": np.mean(s1_data),
            "S1_Std": np.std(s1_data),
            "S1_SampleNum": len(s1_data),
            "S2_Mean": np.mean(s2_data),
            "S2_Std": np.std(s2_data),
            "S2_SampleNum": len(s2_data),
            "Mean_Diff": np.mean(s2_data) - np.mean(s1_data)
        }])
        stats_df = pd.concat([stats_df, new_row], ignore_index=True)
    stats_path = os.path.join(SAVE_DIR, "statistics", "descriptive_statistics.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"Descriptive stats saved:{stats_path}")
    top_regions = stats_df.sort_values("Mean_Diff", key=abs, ascending=False).head(10)
    plt.figure(figsize=(12, 6))
    x = np.arange(len(top_regions))
    width = 0.35
    plt.bar(x - width / 2, top_regions["S1_Mean"], width, label='Session 1')
    plt.bar(x + width / 2, top_regions["S2_Mean"], width, label='Session 2')
    plt.xlabel('Brain Region')
    plt.ylabel('Mean Time Series Amplitude')
    plt.title('Top10 Regions with Largest Mean Difference between Two Sessions')
    plt.xticks(x, top_regions["Region"], rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "region_mean_comparison.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

def run_pairwise_t_tests(features, subject_ids):
    print("Running paired t-test...")
    ttest_results = []
    unique_subjects = np.unique(subject_ids)
    for region_id in tqdm(range(N_REGIONS), desc="T-test per ROI"):
        region_name = f"ROI_{region_id+1}"
        s1_data = []
        s2_data = []
        for sub_id in unique_subjects:
            sub_mask = subject_ids == sub_id
            sub_features = features[sub_mask]
            if len(sub_features) == 2:
                s1_mean = np.mean(sub_features[0, region_id, :])
                s2_mean = np.mean(sub_features[1, region_id, :])
                s1_data.append(s1_mean)
                s2_data.append(s2_mean)
        if len(s1_data) > 0 and len(s2_data) > 0:
            t_stat, p_value = stats.ttest_rel(s1_data, s2_data)
            ttest_results.append({
                "ROI_ID": region_id + 1,
                "Region": region_name,
                "t_value": t_stat,
                "p_value": p_value,
                "Bonferroni_p": p_value * N_REGIONS,
                "SampleNum": len(s1_data)
            })
    ttest_df = pd.DataFrame(ttest_results)
    ttest_df = ttest_df.sort_values("p_value")
    ttest_path = os.path.join(SAVE_DIR, "statistics", "pairwise_ttest_results.csv")
    ttest_df.to_csv(ttest_path, index=False)
    print(f"T-test result saved:{ttest_path}")
    significant_regions = ttest_df[ttest_df["Bonferroni_p"] < 0.05]
    if not significant_regions.empty:
        plt.figure(figsize=(10, 6))
        sns.barplot(x="Region", y="t_value", data=significant_regions)
        plt.axhline(y=0, color='r', linestyle='-', alpha=0.3)
        plt.title('Significant ROIs from Paired T-test (Bonferroni p<0.05)')
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        save_path = os.path.join(SAVE_DIR, "visualizations", "significant_regions_ttest.png")
        plt.savefig(save_path, dpi=300)
        plt.close()

def run_permutation_test(model, test_loader, true_labels, n_permutations=1000):
    print(f"Permutation test(n={n_permutations})...")
    model.to(DEVICE)
    all_features = []
    with torch.no_grad():
        for batch in test_loader:
            features, _, _ = batch
            all_features.append(features.numpy())
    all_features = np.vstack(all_features)
    original_acc = accuracy_score(true_labels, evaluate_model_predictions(model, all_features, true_labels))
    permutation_accs = []
    for i in tqdm(range(n_permutations), desc="Permutation iteration"):
        permuted_labels = np.random.permutation(true_labels)
        permuted_dataset = AAL_FMRI_Dataset(all_features, permuted_labels, np.zeros(len(permuted_labels)))
        permuted_loader = DataLoader(permuted_dataset, batch_size=BATCH_SIZE, shuffle=False)
        perm_preds = []
        perm_true = []
        with torch.no_grad():
            for batch in permuted_loader:
                features, labels, _ = batch
                features, labels = features.to(DEVICE), labels.to(DEVICE)
                outputs = model(features)
                preds = torch.argmax(outputs, dim=1)
                perm_preds.extend(preds.cpu().numpy())
                perm_true.extend(labels.cpu().numpy())
        perm_acc = accuracy_score(perm_true, perm_preds)
        permutation_accs.append(perm_acc)
    p_value = np.mean(np.array(permutation_accs) >= original_acc)
    perm_results = {"Raw_Accuracy": original_acc, "Perm_Mean_Acc": np.mean(permutation_accs), "p_value": p_value, "Perm_Num": n_permutations}
    perm_path = os.path.join(SAVE_DIR, "statistics", "permutation_test_results.txt")
    with open(perm_path, "w") as f:
        for key, value in perm_results.items():
            f.write(f"{key}: {value:.4f}\n" if isinstance(value, float) else f"{key}: {value}\n")
    plt.figure(figsize=(10, 6))
    sns.histplot(permutation_accs, kde=True, label='Permutation Distribution')
    plt.axvline(x=original_acc, color='r', linestyle='--', label=f'Raw Accuracy:{original_acc:.4f}')
    plt.xlabel('Accuracy')
    plt.ylabel('Count')
    plt.title(f'Permutation Test Distribution (p={p_value:.4f})')
    plt.legend()
    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "permutation_test_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Permutation result saved:{perm_path}")
    return p_value

def evaluate_model_predictions(model, features, labels):
    dataset = AAL_FMRI_Dataset(features, labels, np.zeros(len(labels)))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    preds = []
    with torch.no_grad():
        for batch in loader:
            features, _, _ = batch
            features = features.to(DEVICE)
            outputs = model(features)
            batch_preds = torch.argmax(outputs, dim=1)
            preds.extend(batch_preds.cpu().numpy())
    return preds

def run_feature_importance_analysis(model, test_loader, top_n=20):
    print("ROI importance analysis...")
    model.to(DEVICE)
    importance_scores = np.zeros(N_REGIONS)
    test_samples = []
    for batch in test_loader:
        features, _, _ = batch
        test_samples.append(features)
        if len(test_samples) * BATCH_SIZE >= 100:
            break
    test_samples = torch.cat(test_samples, dim=0)[:100]
    test_samples = test_samples.to(DEVICE)
    test_samples.requires_grad_(True)
    outputs = model(test_samples)
    loss = outputs.mean()
    loss.backward()
    gradients = test_samples.grad.data.abs().cpu().numpy()
    importance_scores = np.mean(gradients, axis=(0, 2))
    importance_df = pd.DataFrame({
        "ROI_ID": range(1, N_REGIONS + 1),
        "ROI": [f"ROI_{i}" for i in range(1, N_REGIONS + 1)],
        "Importance_Score": importance_scores
    })
    importance_df = importance_df.sort_values("Importance_Score", ascending=False)
    importance_path = os.path.join(SAVE_DIR, "statistics", "feature_importance.csv")
    importance_df.to_csv(importance_path, index=False)
    top_regions = importance_df.head(top_n)
    plt.figure(figsize=(12, 8))
    sns.barplot(x="Importance_Score", y="ROI", data=top_regions)
    plt.title(f'Top {top_n} Important Brain Regions')
    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "feature_importance.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Importance file saved:{importance_path}")

def plot_feature_distribution(features, labels, n_regions=10):
    plt.figure(figsize=(15, 10))
    region_names = [f"ROI_{i+1}" for i in range(n_regions)]
    for i in range(n_regions):
        plt.subplot(2, 5, i + 1)
        sns.kdeplot(features[labels == 0, i, :].flatten(), label='Session 1', fill=True)
        sns.kdeplot(features[labels == 1, i, :].flatten(), label='Session 2', fill=True)
        plt.title(f"{region_names[i]}")
        plt.xlabel('Time Series Value')
        if i == 0:
            plt.legend()
    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "feature_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Feature distribution plot:{save_path}")

def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_title('Loss Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.grid(alpha=0.3)
    ax2.plot(train_accs, label='Train Acc')
    ax2.plot(val_accs, label='Val Acc')
    ax2.set_title('Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "training_curves.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Train curve saved:{save_path}")

def plot_confusion_matrix(y_true, y_pred, class_names=['Session 1', 'Session 2']):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "confusion_matrix.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved:{save_path}")

# ====================== Main Entry ========================
def main():
    global BASE_PATH, SESSION1_PATH, SESSION2_PATH, T1_PATH
    parser = argparse.ArgumentParser(description='AAL-Conformer fMRI Two-Session Classification')
    parser.add_argument('--base_path', type=str, default=BASE_PATH, help='Root data folder')
    parser.add_argument('--max_subjects', type=int, default=None, help='Limit total subject count')
    parser.add_argument('--force_preprocess', action='store_true', help='Force full preprocessing again')
    args = parser.parse_args()
    BASE_PATH = args.base_path
    SESSION1_PATH = os.path.join(BASE_PATH, "FunImg")
    SESSION2_PATH = os.path.join(BASE_PATH, "S2_FunImg")
    T1_PATH = os.path.join(BASE_PATH, "T1Img")

    # 添加路径存在性检查
    print(f"BASE_PATH: {BASE_PATH}")
    print(f"SESSION1_PATH: {SESSION1_PATH} - Exists: {os.path.exists(SESSION1_PATH)}")
    print(f"SESSION2_PATH: {SESSION2_PATH} - Exists: {os.path.exists(SESSION2_PATH)}")
    print(f"T1_PATH: {T1_PATH} - Exists: {os.path.exists(T1_PATH)}")

    # 列出目录内容
    if os.path.exists(SESSION1_PATH):
        print(f"\nSession1 contents: {os.listdir(SESSION1_PATH)[:10]}")
    if os.path.exists(SESSION2_PATH):
        print(f"Session2 contents: {os.listdir(SESSION2_PATH)[:10]}")

    subject_ids = get_subject_ids(args.max_subjects)
    print("Subject list to process", subject_ids)
    features, labels, subject_ids_all = prepare_dataset(subject_ids, args.force_preprocess)
    print("All sample subject IDs", subject_ids_all)
    (train_features, train_labels), (val_features, val_labels), (test_features, test_labels) = split_dataset_with_paired_design(features, labels, subject_ids_all)
    #train_dataset = AAL_FMRI_Dataset(train_features, train_labels, subject_ids_all[np.isin(subject_ids_all, np.unique(train_labels))])
    #val_dataset = AAL_FMRI_Dataset(val_features, val_labels, subject_ids_all[np.isin(subject_ids_all, np.unique(val_labels))])
    #test_dataset = AAL_FMRI_Dataset(test_features, test_labels, subject_ids_all[np.isin(subject_ids_all, np.unique(test_labels))])
    # ✅ 简单修复：传入空的 subject_ids（因为训练中不需要）
    train_dataset = AAL_FMRI_Dataset(train_features, train_labels, np.zeros(len(train_features)))
    val_dataset = AAL_FMRI_Dataset(val_features, val_labels, np.zeros(len(val_features)))
    test_dataset = AAL_FMRI_Dataset(test_features, test_labels, np.zeros(len(test_features)))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    model = AAL_Conformer()
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    print("Start model training...")
    model = train_model(model, train_loader, val_loader, criterion, optimizer)
    model_path = os.path.join(SAVE_DIR, "models", "aal_conformer_best.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Best model saved: {model_path}")
    print("Start test set evaluation...")
    evaluate_model(model, test_loader)
    run_feature_importance_analysis(model, test_loader)
    print("All pipeline finished")

if __name__ == "__main__":
    main()