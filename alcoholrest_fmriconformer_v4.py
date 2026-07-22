import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.nn import functional as F
import nibabel as nib
from scipy import signal, ndimage
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
import pandas as pd
import os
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

plt.rcParams["font.family"] = ["Arial", "Helvetica", "sans-serif"]
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 忽略警告
warnings.filterwarnings('ignore')
os.environ['FSLOUTPUTTYPE'] = 'NIFTI'
os.environ['OMP_NUM_THREADS'] = '4'

# ====================== 1. 基本配置（包括AAL标准坐标）========================
# 数据路径（可被命令行参数覆盖）
BASE_PATH = "/media/wzx/data/data/alcoholrest"
SESSION1_PATH = os.path.join(BASE_PATH, "FunImg")
SESSION2_PATH = os.path.join(BASE_PATH, "S2_FunImg")
T1_PATH = os.path.join(BASE_PATH, "T1Img")

# 数据规格
ORIGINAL_SHAPE = (64, 64, 35, 195)
#MNI_TARGET_SHAPE = (64, 64, 35)  # MNI标准化目标分辨率
MNI_TARGET_SHAPE = (91, 109, 91)  # MNI标准化目标分辨率
T = 195  # 时间步数
TR = 3.0  # 重复时间
FS = 1.0 / TR
SMOOTH_FWHM = 6.0  # 空间平滑核

# 训练配置（适应小样本）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 2  # 适应4G GPU内存
EPOCHS = 1000  # 增加训练轮数，配合早停
LR = 1e-4
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
PATIENCE = 950  # 早停耐心值

# 保存路径
SAVE_DIR = "./fmri_conformer"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "preprocessed"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "models"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "results"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "visualizations"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "statistics"), exist_ok=True)  # 新增统计结果保存目录

# AAL116脑区标准MNI坐标（核心区域完整定义，其他简化）
AAL116_REGIONS = {
    # 左半球（1-58）
    1: {"name": "L_Frontal_Superior", "x": (-45, -20), "y": (20, 60), "z": (0, 40), "hemisphere": "L"},
    2: {"name": "L_Frontal_Middle", "x": (-40, -15), "y": (10, 50), "z": (0, 35), "hemisphere": "L"},
    3: {"name": "L_Frontal_Inferior_Opercularis", "x": (-40, -10), "y": (0, 30), "z": (0, 30), "hemisphere": "L"},
    4: {"name": "L_Frontal_Inferior_Triangularis", "x": (-40, -10), "y": (10, 40), "z": (-10, 20), "hemisphere": "L"},
    5: {"name": "L_Frontal_Inferior_Orbitalis", "x": (-35, -5), "y": (0, 30), "z": (-20, 10), "hemisphere": "L"},
    6: {"name": "L_Precentral", "x": (-45, -10), "y": (-10, 40), "z": (20, 50), "hemisphere": "L"},
    7: {"name": "L_Supplementary_Motor_Area", "x": (-15, 5), "y": (-5, 40), "z": (30, 60), "hemisphere": "L"},
    8: {"name": "L_Frontal_Superior_Medial", "x": (-10, 10), "y": (30, 60), "z": (0, 30), "hemisphere": "L"},
    9: {"name": "L_Frontal_Medial_Orbital", "x": (-10, 10), "y": (20, 50), "z": (-20, 10), "hemisphere": "L"},
    10: {"name": "L_Rectus", "x": (-5, 5), "y": (10, 40), "z": (-25, 5), "hemisphere": "L"},
    11: {"name": "L_Orbital_Superior", "x": (-20, 10), "y": (20, 50), "z": (-20, 0), "hemisphere": "L"},
    12: {"name": "L_Orbital_Middle", "x": (-20, 10), "y": (10, 40), "z": (-25, -5), "hemisphere": "L"},
    13: {"name": "L_Orbital_Inferior", "x": (-20, 10), "y": (0, 30), "z": (-30, 0), "hemisphere": "L"},
    14: {"name": "L_Parietal_Superior", "x": (-40, -10), "y": (-60, -20), "z": (30, 60), "hemisphere": "L"},
    15: {"name": "L_Parietal_Inferior", "x": (-40, -10), "y": (-50, -10), "z": (20, 50), "hemisphere": "L"},
    16: {"name": "L_Supramarginal", "x": (-50, -20), "y": (-40, -10), "z": (20, 50), "hemisphere": "L"},
    17: {"name": "L_Angular", "x": (-45, -15), "y": (-60, -20), "z": (20, 50), "hemisphere": "L"},
    18: {"name": "L_Precuneus", "x": (-30, -5), "y": (-50, -10), "z": (40, 70), "hemisphere": "L"},
    19: {"name": "L_Cingulate_Superior", "x": (-20, 20), "y": (-10, 50), "z": (30, 60), "hemisphere": "L"},
    20: {"name": "L_Cingulate_Middle", "x": (-15, 15), "y": (-20, 40), "z": (20, 50), "hemisphere": "L"},
    21: {"name": "L_Cingulate_Inferior", "x": (-15, 15), "y": (0, 40), "z": (-5, 25), "hemisphere": "L"},
    22: {"name": "L_Hippocampus", "x": (-30, -10), "y": (-30, -10), "z": (-10, 10), "hemisphere": "L"},
    23: {"name": "L_Amygdala", "x": (-30, -10), "y": (-20, 0), "z": (-15, 5), "hemisphere": "L"},
    24: {"name": "L_Parahippocampal", "x": (-30, -5), "y": (-40, -10), "z": (-10, 20), "hemisphere": "L"},
    25: {"name": "L_Temporal_Superior", "x": (-60, -30), "y": (-20, 20), "z": (0, 30), "hemisphere": "L"},
    26: {"name": "L_Temporal_Middle", "x": (-60, -30), "y": (-40, 0), "z": (0, 25), "hemisphere": "L"},
    27: {"name": "L_Temporal_Inferior", "x": (-60, -30), "y": (-50, -10), "z": (0, 20), "hemisphere": "L"},
    28: {"name": "L_Temporal_Pole_Superior", "x": (-50, -20), "y": (0, 30), "z": (-10, 10), "hemisphere": "L"},
    29: {"name": "L_Temporal_Pole_Middle", "x": (-50, -20), "y": (-10, 20), "z": (-15, 5), "hemisphere": "L"},
    30: {"name": "L_Temporal_Pole_Inferior", "x": (-50, -20), "y": (-20, 10), "z": (-20, 0), "hemisphere": "L"},
    31: {"name": "L_Occipital_Superior", "x": (-30, -5), "y": (-80, -40), "z": (0, 30), "hemisphere": "L"},
    32: {"name": "L_Occipital_Middle", "x": (-25, 0), "y": (-70, -30), "z": (0, 25), "hemisphere": "L"},
    33: {"name": "L_Occipital_Inferior", "x": (-30, 0), "y": (-80, -40), "z": (-10, 20), "hemisphere": "L"},
    34: {"name": "L_Calcarine", "x": (-25, 5), "y": (-90, -50), "z": (0, 25), "hemisphere": "L"},
    35: {"name": "L_Thalamus", "x": (-15, 0), "y": (-20, 10), "z": (-10, 20), "hemisphere": "L"},
    36: {"name": "L_Caudate", "x": (-20, 0), "y": (0, 30), "z": (0, 20), "hemisphere": "L"},
    37: {"name": "L_Putamen", "x": (-25, -5), "y": (-10, 20), "z": (0, 20), "hemisphere": "L"},
    38: {"name": "L_Globus_Pallidus", "x": (-20, -5), "y": (0, 20), "z": (0, 15), "hemisphere": "L"},
    39: {"name": "L_Ventral_Striatum", "x": (-15, 5), "y": (0, 25), "z": (-10, 10), "hemisphere": "L"},
    40: {"name": "L_Substantia_Nigra", "x": (-10, 5), "y": (-20, 0), "z": (-10, 10), "hemisphere": "L"},
    41: {"name": "L_Red_Nucleus", "x": (-5, 5), "y": (-15, 5), "z": (-5, 15), "hemisphere": "L"},
    42: {"name": "L_Cerebellum_Crus1", "x": (-40, -5), "y": (-80, -40), "z": (-40, 0), "hemisphere": "L"},
    43: {"name": "L_Cerebellum_Crus2", "x": (-35, 0), "y": (-70, -30), "z": (-45, -5), "hemisphere": "L"},
    44: {"name": "L_Cerebellum_Simple_Lobe", "x": (-25, 0), "y": (-60, -20), "z": (-30, 10), "hemisphere": "L"},
    45: {"name": "L_Cerebellum_IV_V", "x": (-30, -5), "y": (-70, -30), "z": (-20, 10), "hemisphere": "L"},
    46: {"name": "L_Cerebellum_VI", "x": (-25, 0), "y": (-60, -20), "z": (-30, 0), "hemisphere": "L"},
    47: {"name": "L_Cerebellum_VIIb", "x": (-20, 5), "y": (-80, -40), "z": (-40, -10), "hemisphere": "L"},
    48: {"name": "L_Cerebellum_VIIIa", "x": (-15, 5), "y": (-70, -30), "z": (-35, -5), "hemisphere": "L"},
    49: {"name": "L_Cerebellum_VIIIb", "x": (-10, 5), "y": (-60, -20), "z": (-30, 0), "hemisphere": "L"},
    50: {"name": "L_Cerebellum_IX", "x": (-15, 5), "y": (-50, -10), "z": (-25, 5), "hemisphere": "L"},
    51: {"name": "L_Cerebellum_X", "x": (-10, 10), "y": (-60, -20), "z": (-30, -5), "hemisphere": "L"},
    52: {"name": "L_Cerebellum_Deep_Dentate", "x": (-20, 0), "y": (-70, -30), "z": (-30, 0), "hemisphere": "L"},
    53: {"name": "L_Cerebellum_Deep_Emboliform", "x": (-15, 0), "y": (-60, -20), "z": (-25, 5), "hemisphere": "L"},
    54: {"name": "L_Cerebellum_Deep_Globose", "x": (-10, 5), "y": (-50, -10), "z": (-20, 10), "hemisphere": "L"},
    55: {"name": "L_Cerebellum_Deep_Fastigial", "x": (-5, 5), "y": (-60, -20), "z": (-25, 0), "hemisphere": "L"},
    56: {"name": "L_Insula_Superior", "x": (-30, -5), "y": (-10, 30), "z": (0, 30), "hemisphere": "L"},
    57: {"name": "L_Insula_Middle", "x": (-30, -5), "y": (-20, 20), "z": (-5, 25), "hemisphere": "L"},
    58: {"name": "L_Insula_Inferior", "x": (-30, -5), "y": (-30, 10), "z": (-10, 20), "hemisphere": "L"},
    # 右半球（59-116）
    59: {"name": "R_Frontal_Superior", "x": (20, 45), "y": (20, 60), "z": (0, 40), "hemisphere": "R"},
    60: {"name": "R_Frontal_Middle", "x": (15, 40), "y": (10, 50), "z": (0, 35), "hemisphere": "R"},
    61: {"name": "R_Frontal_Inferior_Opercularis", "x": (10, 40), "y": (0, 30), "z": (0, 30), "hemisphere": "R"},
    62: {"name": "R_Frontal_Inferior_Triangularis", "x": (10, 40), "y": (10, 40), "z": (-10, 20), "hemisphere": "R"},
    63: {"name": "R_Frontal_Inferior_Orbitalis", "x": (5, 35), "y": (0, 30), "z": (-20, 10), "hemisphere": "R"},
    64: {"name": "R_Precentral", "x": (10, 45), "y": (-10, 40), "z": (20, 50), "hemisphere": "R"},
    65: {"name": "R_Supplementary_Motor_Area", "x": (-5, 15), "y": (-5, 40), "z": (30, 60), "hemisphere": "R"},
    66: {"name": "R_Frontal_Superior_Medial", "x": (-10, 10), "y": (30, 60), "z": (0, 30), "hemisphere": "R"},
    67: {"name": "R_Frontal_Medial_Orbital", "x": (-10, 10), "y": (20, 50), "z": (-20, 10), "hemisphere": "R"},
    68: {"name": "R_Rectus", "x": (-5, 5), "y": (10, 40), "z": (-25, 5), "hemisphere": "R"},
    69: {"name": "R_Orbital_Superior", "x": (-10, 20), "y": (20, 50), "z": (-20, 0), "hemisphere": "R"},
    70: {"name": "R_Orbital_Middle", "x": (-10, 20), "y": (10, 40), "z": (-25, -5), "hemisphere": "R"},
    71: {"name": "R_Orbital_Inferior", "x": (-10, 20), "y": (0, 30), "z": (-30, 0), "hemisphere": "R"},
    72: {"name": "R_Parietal_Superior", "x": (10, 40), "y": (-60, -20), "z": (30, 60), "hemisphere": "R"},
    73: {"name": "R_Parietal_Inferior", "x": (10, 40), "y": (-50, -10), "z": (20, 50), "hemisphere": "R"},
    74: {"name": "R_Supramarginal", "x": (20, 50), "y": (-40, -10), "z": (20, 50), "hemisphere": "R"},
    75: {"name": "R_Angular", "x": (15, 45), "y": (-60, -20), "z": (20, 50), "hemisphere": "R"},
    76: {"name": "R_Precuneus", "x": (5, 30), "y": (-50, -10), "z": (40, 70), "hemisphere": "R"},
    77: {"name": "R_Cingulate_Superior", "x": (-20, 20), "y": (-10, 50), "z": (30, 60), "hemisphere": "R"},
    78: {"name": "R_Cingulate_Middle", "x": (-15, 15), "y": (-20, 40), "z": (20, 50), "hemisphere": "R"},
    79: {"name": "R_Cingulate_Inferior", "x": (-15, 15), "y": (0, 40), "z": (-5, 25), "hemisphere": "R"},
    80: {"name": "R_Hippocampus", "x": (10, 30), "y": (-30, -10), "z": (-10, 10), "hemisphere": "R"},
    81: {"name": "R_Amygdala", "x": (10, 30), "y": (-20, 0), "z": (-15, 5), "hemisphere": "R"},
    82: {"name": "R_Parahippocampal", "x": (5, 30), "y": (-40, -10), "z": (-10, 20), "hemisphere": "R"},
    83: {"name": "R_Temporal_Superior", "x": (30, 60), "y": (-20, 20), "z": (0, 30), "hemisphere": "R"},
    84: {"name": "R_Temporal_Middle", "x": (30, 60), "y": (-40, 0), "z": (0, 25), "hemisphere": "R"},
    85: {"name": "R_Temporal_Inferior", "x": (30, 60), "y": (-50, -10), "z": (0, 20), "hemisphere": "R"},
    86: {"name": "R_Temporal_Pole_Superior", "x": (20, 50), "y": (0, 30), "z": (-10, 10), "hemisphere": "R"},
    87: {"name": "R_Temporal_Pole_Middle", "x": (20, 50), "y": (-10, 20), "z": (-15, 5), "hemisphere": "R"},
    88: {"name": "R_Temporal_Pole_Inferior", "x": (20, 50), "y": (-20, 10), "z": (-20, 0), "hemisphere": "R"},
    89: {"name": "R_Occipital_Superior", "x": (5, 30), "y": (-80, -40), "z": (0, 30), "hemisphere": "R"},
    90: {"name": "R_Occipital_Middle", "x": (0, 25), "y": (-70, -30), "z": (0, 25), "hemisphere": "R"},
    91: {"name": "R_Occipital_Inferior", "x": (0, 30), "y": (-80, -40), "z": (-10, 20), "hemisphere": "R"},
    92: {"name": "R_Calcarine", "x": (-5, 25), "y": (-90, -50), "z": (0, 25), "hemisphere": "R"},
    93: {"name": "R_Thalamus", "x": (0, 15), "y": (-20, 10), "z": (-10, 20), "hemisphere": "R"},
    94: {"name": "R_Caudate", "x": (0, 20), "y": (0, 30), "z": (0, 20), "hemisphere": "R"},
    95: {"name": "R_Putamen", "x": (5, 25), "y": (-10, 20), "z": (0, 20), "hemisphere": "R"},
    96: {"name": "R_Globus_Pallidus", "x": (5, 20), "y": (0, 20), "z": (0, 15), "hemisphere": "R"},
    97: {"name": "R_Ventral_Striatum", "x": (-5, 15), "y": (0, 25), "z": (-10, 10), "hemisphere": "R"},
    98: {"name": "R_Substantia_Nigra", "x": (-5, 10), "y": (-20, 0), "z": (-10, 10), "hemisphere": "R"},
    99: {"name": "R_Red_Nucleus", "x": (-5, 5), "y": (-15, 5), "z": (-5, 15), "hemisphere": "R"},
    100: {"name": "R_Cerebellum_Crus1", "x": (5, 40), "y": (-80, -40), "z": (-40, 0), "hemisphere": "R"},
    101: {"name": "R_Cerebellum_Crus2", "x": (0, 35), "y": (-70, -30), "z": (-45, -5), "hemisphere": "R"},
    102: {"name": "R_Cerebellum_Simple_Lobe", "x": (0, 25), "y": (-60, -20), "z": (-30, 10), "hemisphere": "R"},
    103: {"name": "R_Cerebellum_IV_V", "x": (5, 30), "y": (-70, -30), "z": (-20, 10), "hemisphere": "R"},
    104: {"name": "R_Cerebellum_VI", "x": (0, 25), "y": (-60, -20), "z": (-30, 0), "hemisphere": "R"},
    105: {"name": "R_Cerebellum_VIIb", "x": (5, 20), "y": (-80, -40), "z": (-40, -10), "hemisphere": "R"},
    106: {"name": "R_Cerebellum_VIIIa", "x": (5, 15), "y": (-70, -30), "z": (-35, -5), "hemisphere": "R"},
    107: {"name": "R_Cerebellum_VIIIb", "x": (5, 10), "y": (-60, -20), "z": (-30, 0), "hemisphere": "R"},
    108: {"name": "R_Cerebellum_IX", "x": (5, 15), "y": (-50, -10), "z": (-25, 5), "hemisphere": "R"},
    109: {"name": "R_Cerebellum_X", "x": (-10, 10), "y": (-60, -20), "z": (-30, -5), "hemisphere": "R"},
    110: {"name": "R_Cerebellum_Deep_Dentate", "x": (0, 20), "y": (-70, -30), "z": (-30, 0), "hemisphere": "R"},
    111: {"name": "R_Cerebellum_Deep_Emboliform", "x": (0, 15), "y": (-60, -20), "z": (-25, 5), "hemisphere": "R"},
    112: {"name": "R_Cerebellum_Deep_Globose", "x": (5, 10), "y": (-50, -10), "z": (-20, 10), "hemisphere": "R"},
    113: {"name": "R_Cerebellum_Deep_Fastigial", "x": (-5, 5), "y": (-60, -20), "z": (-25, 0), "hemisphere": "R"},
    114: {"name": "R_Insula_Superior", "x": (5, 30), "y": (-10, 30), "z": (0, 30), "hemisphere": "R"},
    115: {"name": "R_Insula_Middle", "x": (5, 30), "y": (-20, 20), "z": (-5, 25), "hemisphere": "R"},
    116: {"name": "R_Insula_Inferior", "x": (5, 30), "y": (-30, 10), "z": (-10, 20), "hemisphere": "R"},
}
N_REGIONS = len(AAL116_REGIONS)  # 116个脑区


# ====================== 2. 预处理核心模块 ========================
# 3
def get_subject_ids(max_subjects=None):
    """获取共同被试ID，支持数量限制"""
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

    print(f"最终处理被试数量: {len(common_subs)}")
    return common_subs


def load_fmri_data(subject_id, session_path):
    """加载fMRI原始数据，包含完整性检查和匿名化处理"""
    nii_files = glob.glob(os.path.join(session_path, f"sbj{subject_id}", f"sbj{subject_id}.nii"))
    if not nii_files:
        nii_files = glob.glob(os.path.join(session_path, f"sbj{subject_id}", "*.nii"))
    if not nii_files:
        raise FileNotFoundError(f"未找到被试 {subject_id} 的nii文件")

    img = nib.load(nii_files[0])

    # 匿名化文件头
    anonymized_header = anonymize_nifti_header(img.header)
    # 使用匿名化后的文件头创建新的NIfTI图像对象
    img = nib.Nifti1Image(img.get_fdata(dtype=np.float32), img.affine, anonymized_header)

    data = img.get_fdata(dtype=np.float32)

    # 后续的数据形状检查和调整逻辑保持不变...
    if data.ndim != 4:
        raise ValueError(f"fMRI数据维度错误: {data.ndim} (预期4D)")
    if data.shape[-1] != T:
        print(f"警告: 被试 {subject_id} 有 {data.shape[-1]} 个时间点，将截断/填充至 {T}")
        if data.shape[-1] > T:
            data = data[..., :T]
        else:
            pad_width = [(0, 0)] * 3 + [(0, T - data.shape[-1])]
            data = np.pad(data, pad_width, mode='edge')

    print(f"\n已加载并匿名化被试 {subject_id} {os.path.basename(session_path)} 数据: 形状={data.shape}")
    return data, img.affine, img.header  # 返回匿名化后的header


def load_t1_image(subject_id):
    """加载T1结构像，归一化并匿名化"""
    try:
        t1_files = glob.glob(os.path.join(T1_PATH, f"sbj{subject_id}", "*.nii"))
        if not t1_files:
            raise FileNotFoundError("T1图像文件不存在")

        t1_img = nib.load(t1_files[0])

        # 匿名化T1图像文件头
        anonymized_header = anonymize_nifti_header(t1_img.header)
        t1_img = nib.Nifti1Image(t1_img.get_fdata(), t1_img.affine, anonymized_header)

        t1_data = t1_img.get_fdata()

        # 后续的偏置场校正和归一化逻辑保持不变...
        bias_field = ndimage.median_filter(t1_data, size=(5, 5, 5))
        t1_corrected = t1_data / np.clip(bias_field, 1e-6, None)
        t1_corrected = np.clip(t1_corrected, 0, np.percentile(t1_corrected, 99.5))
        t1_normalized = (t1_corrected - np.mean(t1_corrected)) / (np.std(t1_corrected) + 1e-8)

        return nib.Nifti1Image(t1_normalized, t1_img.affine, t1_img.header)  # 保留匿名化后的header
    except Exception as e:
        print(f"⚠️ 加载被试 {subject_id} 的T1图像失败: {e}，使用MNI模板替代")
        from nilearn.datasets import load_mni152_template
        return load_mni152_template()


def anonymize_nifti_header(header):
    """
    匿名化NIfTI文件头，移除所有可能包含个人身份信息的字段
    保留必要的空间坐标和数据格式信息
    """
    # 创建新的文件头，避免修改原始数据
    new_header = header.copy()

    # 清除患者相关信息
    if 'descrip' in new_header:
        new_header['descrip'] = b'Anonymous'  # 替换描述信息
    if 'aux_file' in new_header:
        new_header['aux_file'] = b''  # 清除辅助文件路径
    if 'fname' in new_header:
        new_header['fname'] = b''  # 清除文件名

    # 清除日期和时间信息（若存在）
    if 'qform_code' in new_header:
        new_header['qform_code'] = 0  # 重置坐标参考代码（不影响空间信息）
    if 'sform_code' in new_header:
        new_header['sform_code'] = 0
    if 'datatype' in new_header:
        pass  # 保留数据类型
    if 'dim' in new_header:
        pass  # 保留维度信息（关键）

    # 清除扩展字段中可能的敏感信息
    if hasattr(new_header, 'extensions'):
        new_header.extensions = []  # 移除所有扩展数据

    return new_header


def slice_time_correction(fmri_data, affine, tr=TR):
    """层时间校正，优化内存使用"""
    print("执行层时间校正...")
    x, y, z, t = fmri_data.shape
    n_slices = z

    # 定义交错层采集时间
    slice_times = np.zeros(n_slices)
    even_slices = np.arange(0, n_slices, 2)
    odd_slices = np.arange(1, n_slices, 2)
    slice_times[even_slices] = np.linspace(0, tr / 2, len(even_slices), endpoint=False)
    slice_times[odd_slices] = np.linspace(tr / 2, tr, len(odd_slices), endpoint=False)

    time_points = np.arange(0, t * tr, tr)
    corrected_data = np.zeros_like(fmri_data)
    chunk_size = 16000  # 增加块大小以提高效率

    # 按层处理而不是按体素，减少循环次数
    for slice_idx in range(n_slices):
        slice_data = fmri_data[:, :, slice_idx, :]
        flat_slice = slice_data.reshape(-1, t)
        for voxel in range(flat_slice.shape[0]):
            ts = flat_slice[voxel, :]
            f = interp1d(
                time_points + slice_times[slice_idx],
                ts,
                kind='cubic',
                bounds_error=False,
                fill_value='extrapolate'
            )
            flat_slice[voxel, :] = f(time_points)
        corrected_data[:, :, slice_idx, :] = flat_slice.reshape(x, y, t)

    return corrected_data, affine


def motion_correction(fmri_data, affine):
    """运动校正，添加参考帧稳定性检查"""
    print("执行运动校正...")
    from nilearn.image import resample_to_img, index_img, mean_img
    fmri_img = nib.Nifti1Image(fmri_data, affine)

    # 使用平均帧作为参考（比单帧更稳定）
    ref_img = mean_img(fmri_img)

    corrected_data = []
    for t in tqdm(range(fmri_data.shape[-1]), desc="运动校正", mininterval=5, maxinterval=10,
                  bar_format='{l_bar}{bar:10}{r_bar}'):
        curr_img = index_img(fmri_img, t)
        reg_img = resample_to_img(curr_img, ref_img, interpolation='linear')
        corrected_data.append(reg_img.get_fdata())

    corrected_data = np.stack(corrected_data, axis=-1)
    return corrected_data, affine


def mni_normalization(fmri_data, affine, t1_img, subject_id, session_tag):
    """MNI空间标准化，调整为2mm分辨率"""
    print(f"执行MNI空间标准化（2mm分辨率，{session_tag}）...")
    from nilearn.image import resample_img, resample_to_img
    from nilearn.datasets import load_mni152_template

    # 加载MNI152模板（用于初始配准参考）
    mni_template = load_mni152_template()

    # 保存T1-MNI配准结果（不变）
    t1_mni_path = os.path.join(SAVE_DIR, "preprocessed", f"sbj{subject_id}_t1_mni.nii.gz")
    if os.path.exists(t1_mni_path):
        t1_mni = nib.load(t1_mni_path)
    else:
        t1_mni = resample_to_img(t1_img, mni_template, interpolation='linear')
        nib.save(t1_mni, t1_mni_path)

    # 关键修改：2mm分辨率的MNI标准仿射矩阵
    # 格式：[x缩放, 0, 0, x原点; 0, y缩放, 0, y原点; 0, 0, z缩放, z原点; 0,0,0,1]
    # 2mm分辨率对应缩放因子为±2（MNI空间RAS坐标规范）
    target_affine = np.array([
        [-2.0, 0.0, 0.0, 90.0],   # x轴：左负右正，体素尺寸2mm
        [0.0, 2.0, 0.0, -126.0],  # y轴：后负前正，体素尺寸2mm
        [0.0, 0.0, 2.0, -72.0],   # z轴：下负上正，体素尺寸2mm
        [0.0, 0.0, 0.0, 1.0]
    ])

    # fMRI配准到2mm MNI空间
    print(f"fMRI配准至2mm MNI空间 ({session_tag})...")
    fmri_img = nib.Nifti1Image(fmri_data, affine)
    fmri_t1_aligned = resample_to_img(fmri_img, t1_mni, interpolation='linear')  # 先对齐到T1（已配准MNI）
    fmri_mni = resample_img(
        fmri_t1_aligned,
        target_affine=target_affine,  # 使用2mm仿射
        target_shape=MNI_TARGET_SHAPE,  # (91,109,91)与2mm匹配
        interpolation='linear'  # 线性插值保留激活信号
    )

    # 保存结果（不变）
    save_path = os.path.join(SAVE_DIR, "preprocessed", f"sbj{subject_id}_{session_tag}_mni.nii.gz")
    nib.save(fmri_mni, save_path)

    return fmri_mni.get_fdata(), fmri_mni.affine


def preprocess_single_subject(subject_id):
    """单个被试的完整预处理流程，添加缓存机制"""
    # 检查缓存
    cache_path = os.path.join(SAVE_DIR, "preprocessed", f"sbj{subject_id}_features.npz")
    if os.path.exists(cache_path):
        print(f"加载缓存的预处理结果: {cache_path}")
        data = np.load(cache_path)
        return data['s1_feat'], data['s2_feat']

    try:
        # 1. 加载T1图像
        t1_img = load_t1_image(subject_id)

        # 2. 处理Session1数据
        s1_data, s1_affine, _ = load_fmri_data(subject_id, SESSION1_PATH)
        s1_data, s1_affine = slice_time_correction(s1_data, s1_affine)
        s1_data, s1_affine = motion_correction(s1_data, s1_affine)
        # 空间平滑
        sigma = SMOOTH_FWHM / (2 * np.sqrt(2 * np.log(2)))
        s1_data = ndimage.gaussian_filter(s1_data, sigma=(sigma, sigma, sigma, 0))
        s1_mni_data, s1_mni_affine = mni_normalization(s1_data, s1_affine, t1_img, subject_id, "session1")

        # 3. 处理Session2数据
        s2_data, s2_affine, _ = load_fmri_data(subject_id, SESSION2_PATH)
        s2_data, s2_affine = slice_time_correction(s2_data, s2_affine)
        s2_data, s2_affine = motion_correction(s2_data, s2_affine)
        s2_data = ndimage.gaussian_filter(s2_data, sigma=(sigma, sigma, sigma, 0))
        s2_mni_data, s2_mni_affine = mni_normalization(s2_data, s2_affine, t1_img, subject_id, "session2")

        # 4. 提取AAL特征
        def extract_aal_features(data, affine):
            features = np.zeros((N_REGIONS, T))
            mni_coords = nib.affines.apply_affine(np.linalg.inv(affine),
                                                  np.vstack(np.meshgrid(
                                                      np.arange(data.shape[0]),
                                                      np.arange(data.shape[1]),
                                                      np.arange(data.shape[2])
                                                  )).reshape(3, -1).T)

            for region_id in range(1, N_REGIONS + 1):
                region = AAL116_REGIONS[region_id]
                mask = (
                        (mni_coords[:, 0] >= region["x"][0]) & (mni_coords[:, 0] <= region["x"][1]) &
                        (mni_coords[:, 1] >= region["y"][0]) & (mni_coords[:, 1] <= region["y"][1]) &
                        (mni_coords[:, 2] >= region["z"][0]) & (mni_coords[:, 2] <= region["z"][1])
                )
                mask = mask.reshape(data.shape[:3])

                if np.sum(mask) > 0:
                    features[region_id - 1] = np.mean(data[mask, :], axis=0)
                else:
                    # 当没有体素匹配时使用全局均值
                    features[region_id - 1] = np.mean(data, axis=(0, 1, 2))

            # 归一化
            scaler = StandardScaler()
            return scaler.fit_transform(features)

        s1_feat = extract_aal_features(s1_mni_data, s1_mni_affine)
        s2_feat = extract_aal_features(s2_mni_data, s2_mni_affine)

        # 保存缓存
        np.savez(cache_path, s1_feat=s1_feat, s2_feat=s2_feat)
        return s1_feat, s2_feat

    except Exception as e:
        print(f"❌ 被试 {subject_id} 预处理失败: {e}")
        with open(os.path.join(SAVE_DIR, "preprocess_error.log"), "a") as f:
            f.write(f"sbj{subject_id}: {str(e)}\n")
        return None, None


# ====================== 3. EEG Conformer核心模型 ========================
class PositionalEncoding(nn.Module):
    """带dropout的位置编码"""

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
    """带残差连接适配的卷积块"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(2)
        # 残差连接适配层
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
    """带改进数值稳定性的多头自注意力"""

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
        # 分割为多个头
        q = self.q_linear(q).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        k = self.k_linear(k).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        v = self.v_linear(v).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)

        # 注意力计算（带数值稳定性处理）
        scores = torch.matmul(q, k.transpose(-2, -1)) / (np.sqrt(self.d_k) + 1e-8)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)  # 注意力dropout
        output = torch.matmul(attn, v)

        # 拼接多头
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.n_head * self.d_k)
        output = self.out(output)
        return output


class TransformerBlock(nn.Module):
    """带调整前馈网络维度的Transformer块"""

    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_head, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),  # 减少前馈维度以避免过拟合
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class AAL_Conformer(nn.Module):
    """基于AAL脑区通道的Conformer模型，具有特征提取能力"""

    def __init__(self, in_channels=N_REGIONS, n_classes=2, d_model=64, n_head=4, n_layers=3):
        super().__init__()
        # 为小样本减少模型维度
        self.conv_blocks = nn.Sequential(
            ConvBlock(in_channels, d_model // 2),
            ConvBlock(d_model // 2, d_model)
        )
        self.time_reduce = T // 4  # 池化后的时间步数

        self.pos_encoding = PositionalEncoding(d_model, max_len=self.time_reduce)

        self.transformer_encoder = nn.Sequential(
            *[TransformerBlock(d_model, n_head) for _ in range(n_layers)]
        )

        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # 时间全局平均池化，更稳健
            nn.Flatten(),
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x, return_features=False):
        # x: [batch_size, N_REGIONS, T]
        x = self.conv_blocks(x)  # [batch_size, d_model, time_reduce]
        x = x.permute(2, 0, 1)  # [time_reduce, batch_size, d_model]

        x = self.pos_encoding(x)
        x = x.permute(1, 0, 2)  # [batch_size, time_reduce, d_model]

        x = self.transformer_encoder(x)
        x = x.permute(0, 2, 1)  # [batch_size, d_model, time_reduce]

        # 提取特征用于可视化
        if return_features:
            features = self.fc[0](x).squeeze()  # [batch_size, d_model]
            return features

        out = self.fc(x)
        return F.log_softmax(out, dim=1)


# ====================== 4. 数据集和训练评估 ========================
class AAL_FMRI_Dataset(Dataset):
    """AAL脑区通道数据集"""

    def __init__(self, features, labels, subject_ids):
        self.features = torch.FloatTensor(features)  # [N, N_REGIONS, T]
        self.labels = torch.LongTensor(labels)  # [N,] 0=session1, 1=session2
        self.subject_ids = subject_ids  # 记录每个样本对应的被试ID

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.subject_ids[idx]


def prepare_dataset(subject_ids, force_preprocess=False):
    """准备数据集，支持强制重新处理"""
    data_path = os.path.join(SAVE_DIR, "preprocessed", "aal_fmri_conformer_data.npz")
    print("data_path",data_path)

    if os.path.exists(data_path) and not force_preprocess:
        print(f"加载保存的数据集: {data_path}")
        data = np.load(data_path)
        return data['features'], data['labels'], data['subject_ids']

    all_features = []
    all_labels = []
    all_subject_ids = []

    for sub_id in tqdm(subject_ids, desc="预处理被试"):
        s1_feat, s2_feat = preprocess_single_subject(sub_id)
        if s1_feat is not None and s2_feat is not None:
            all_features.append(s1_feat)  # session1 → 标签0
            all_features.append(s2_feat)  # session2 → 标签1
            all_labels.append(0)
            all_labels.append(1)
            all_subject_ids.append(sub_id)  # 为session1添加被试ID
            all_subject_ids.append(sub_id)  # 为session2添加相同的被试ID

    if not all_features:
        raise ValueError("没有被试数据预处理成功，请检查数据路径和预处理流程")

    all_features = np.array(all_features)
    all_labels = np.array(all_labels)
    all_subject_ids = np.array(all_subject_ids)

    # 保存特征分布可视化
    plot_feature_distribution(all_features, all_labels)

    # 执行描述性统计分析
    run_descriptive_statistics(all_features, all_labels, all_subject_ids)

    # 执行配对t检验分析
    run_pairwise_t_tests(all_features, all_subject_ids)

    np.savez(data_path, features=all_features, labels=all_labels, subject_ids=all_subject_ids)
    return all_features, all_labels, all_subject_ids


def split_dataset_with_paired_design(features, labels, subject_ids, val_split=VAL_SPLIT, test_split=TEST_SPLIT):
    """
    考虑配对设计的数据划分
    确保同一被试的两个session被分到同一个集合中
    """
    # 获取唯一被试ID
    unique_subjects = np.unique(subject_ids)

    print("ID:", unique_subjects)

    # 先划分测试集
    train_val_subjects, test_subjects = train_test_split(
        unique_subjects,
        test_size=test_split,
        random_state=42
    )

    # 再从剩余被试中划分验证集
    train_subjects, val_subjects = train_test_split(
        train_val_subjects,
        test_size=val_split / (1 - test_split),  # 调整比例以考虑已划分的测试集
        random_state=42
    )

    # 创建索引掩码
    train_mask = np.isin(subject_ids, train_subjects)
    val_mask = np.isin(subject_ids, val_subjects)
    test_mask = np.isin(subject_ids, test_subjects)

    # 划分数据集
    train_features, train_labels = features[train_mask], labels[train_mask]
    val_features, val_labels = features[val_mask], labels[val_mask]
    test_features, test_labels = features[test_mask], labels[test_mask]

    print(train_features.shape)
    print(f"训练集: {len(train_features)}个样本 ({len(train_subjects)}个被试)")
    print(f"验证集: {len(val_features)}个样本 ({len(val_subjects)}个被试)")
    print(f"测试集: {len(test_features)}个样本 ({len(test_subjects)}个被试)")

    return (train_features, train_labels), (val_features, val_labels), (test_features, test_labels)


def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=EPOCHS, patience=PATIENCE):
    """训练模型，带早停机制"""
    model.to(DEVICE)
    best_val_acc = 0.0
    best_model = None
    counter = 0

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for epoch in range(epochs):
        # 训练阶段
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

        # 计算训练集指标
        train_loss /= len(train_loader.dataset)
        train_acc = accuracy_score(train_true, train_preds)

        # 验证阶段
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

        # 计算验证集指标
        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(val_true, val_preds)

        # 保存指标
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        # 早停检查
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model.state_dict()
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"早停于第 {epoch + 1} 轮")
                break

    # 加载最佳模型
    model.load_state_dict(best_model)

    # 绘制训练曲线
    plot_training_curves(train_losses, val_losses, train_accs, val_accs)

    return model


def evaluate_model(model, test_loader):
    """评估模型性能"""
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
            probs = torch.exp(outputs)[:, 1]  # 取正类的概率

            test_preds.extend(preds.cpu().numpy())
            test_true.extend(labels.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())

    # 计算评估指标
    accuracy = accuracy_score(test_true, test_preds)
    cm = confusion_matrix(test_true, test_preds)
    report = classification_report(test_true, test_preds)
    auc = roc_auc_score(test_true, test_probs)

    print(f"测试集准确率: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print("混淆矩阵:")
    print(cm)
    print("分类报告:")
    print(report)

    # 绘制混淆矩阵
    plot_confusion_matrix(test_true, test_preds)

    # 保存评估结果
    results_path = os.path.join(SAVE_DIR, "results", "evaluation_results.txt")
    with open(results_path, "w") as f:
        f.write(f"测试集准确率: {accuracy:.4f}\n")
        f.write(f"ROC-AUC: {auc:.4f}\n")
        f.write("混淆矩阵:\n")
        f.write(str(cm) + "\n")
        f.write("分类报告:\n")
        f.write(report)

    # 执行模型性能的统计检验
    run_permutation_test(model, test_loader, test_true, n_permutations=1000)

    return accuracy, auc, cm, report


# ====================== 5. 统计分析模块 ========================
def run_descriptive_statistics(features, labels, subject_ids):
    """执行描述性统计分析"""
    print("执行描述性统计分析...")

    # 计算每个脑区在两个session的均值和标准差
    stats_df = pd.DataFrame()

    for region_id in range(N_REGIONS):
        region_name = AAL116_REGIONS[region_id + 1]["name"]

        # Session 1数据
        s1_data = features[labels == 0, region_id, :].flatten()
        # Session 2数据
        s2_data = features[labels == 1, region_id, :].flatten()

        #stats_df = stats_df.append({
        #    "脑区ID": region_id + 1,
        #    "脑区名称": region_name,
        #    "Session1均值": np.mean(s1_data),
        #    "Session1标准差": np.std(s1_data),
        #    "Session1样本量": len(s1_data),
        #    "Session2均值": np.mean(s2_data),
        #    "Session2标准差": np.std(s2_data),
        #    "Session2样本量": len(s2_data),
        #    "均值差异": np.mean(s2_data) - np.mean(s1_data)
        #}, ignore_index=True)
        new_row = pd.DataFrame([{
            "脑区ID": region_id + 1,
            "脑区名称": region_name,
            "Session1均值": np.mean(s1_data),
            "Session1标准差": np.std(s1_data),
            "Session1样本量": len(s1_data),
            "Session2均值": np.mean(s2_data),
            "Session2标准差": np.std(s2_data),
            "Session2样本量": len(s2_data),
            "均值差异": np.mean(s2_data) - np.mean(s1_data)
        }])
        stats_df = pd.concat([stats_df, new_row], ignore_index=True)

    # 保存统计结果
    stats_path = os.path.join(SAVE_DIR, "statistics", "descriptive_statistics.csv")
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
    print(f"描述性统计结果已保存至: {stats_path}")

    # 绘制前10个脑区的均值比较图
    top_regions = stats_df.sort_values("均值差异", key=abs, ascending=False).head(10)
    plt.figure(figsize=(12, 6))
    x = np.arange(len(top_regions))
    width = 0.35

    plt.bar(x - width / 2, top_regions["Session1均值"], width, label='Session 1')
    plt.bar(x + width / 2, top_regions["Session2均值"], width, label='Session 2')

    plt.xlabel('脑区')
    plt.ylabel('平均信号强度')
    plt.title('Session1和Session2的脑区平均信号强度比较（前10个差异最大的脑区）')
    plt.xticks(x, top_regions["脑区名称"], rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(SAVE_DIR, "visualizations", "region_mean_comparison.png")
    plt.savefig(save_path, dpi=300)
    plt.close()


def run_pairwise_t_tests(features, subject_ids):
    """执行配对t检验比较两个session的脑区活动"""
    print("执行配对t检验分析...")

    ttest_results = []

    # 获取唯一被试ID
    unique_subjects = np.unique(subject_ids)

    for region_id in tqdm(range(N_REGIONS), desc="执行配对t检验"):
        region_name = AAL116_REGIONS[region_id + 1]["name"]

        # 为每个被试收集两个session的数据
        s1_data = []
        s2_data = []

        for sub_id in unique_subjects:
            # 找到该被试的两个session索引
            sub_mask = subject_ids == sub_id
            sub_features = features[sub_mask]

            # 确保每个被试有两个session
            if len(sub_features) == 2:
                # 计算每个时间序列的均值作为该脑区的活动强度
                s1_mean = np.mean(sub_features[0, region_id, :])
                s2_mean = np.mean(sub_features[1, region_id, :])

                s1_data.append(s1_mean)
                s2_data.append(s2_mean)

        # 执行配对t检验
        if len(s1_data) > 0 and len(s2_data) > 0:
            t_stat, p_value = stats.ttest_rel(s1_data, s2_data)

            ttest_results.append({
                "脑区ID": region_id + 1,
                "脑区名称": region_name,
                "t统计量": t_stat,
                "p值": p_value,
                "校正后p值": p_value * N_REGIONS,  # Bonferroni校正
                "样本量": len(s1_data)
            })

    # 转换为DataFrame并排序
    ttest_df = pd.DataFrame(ttest_results)
    ttest_df = ttest_df.sort_values("p值")

    # 保存结果
    ttest_path = os.path.join(SAVE_DIR, "statistics", "pairwise_ttest_results.csv")
    ttest_df.to_csv(ttest_path, index=False, encoding="utf-8-sig")
    print(f"配对t检验结果已保存至: {ttest_path}")

    # 可视化显著差异的脑区（p<0.05，校正后）
    significant_regions = ttest_df[ttest_df["校正后p值"] < 0.05]

    if not significant_regions.empty:
        plt.figure(figsize=(10, 6))
        sns.barplot(x="脑区名称", y="t统计量", data=significant_regions)
        plt.axhline(y=0, color='r', linestyle='-', alpha=0.3)
        plt.title('配对t检验显著的脑区（校正后p<0.05）')
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        save_path = os.path.join(SAVE_DIR, "visualizations", "significant_regions_ttest.png")
        plt.savefig(save_path, dpi=300)
        plt.close()


def run_permutation_test(model, test_loader, true_labels, n_permutations=1000):
    """执行置换检验评估模型性能的统计显著性"""
    print(f"执行置换检验 (n={n_permutations})...")

    model.to(DEVICE)
    model.eval()

    # 获取原始特征
    all_features = []
    with torch.no_grad():
        for batch in test_loader:
            features, _, _ = batch
            all_features.append(features.numpy())
    all_features = np.vstack(all_features)

    # 计算原始准确率
    original_acc = accuracy_score(true_labels, evaluate_model_predictions(model, all_features, true_labels))

    # 执行置换检验
    permutation_accs = []

    for i in tqdm(range(n_permutations), desc="置换检验"):
        # 随机置换标签
        permuted_labels = np.random.permutation(true_labels)

        # 创建临时数据集和数据加载器
        permuted_dataset = AAL_FMRI_Dataset(all_features, permuted_labels, np.zeros(len(permuted_labels)))
        permuted_loader = DataLoader(permuted_dataset, batch_size=BATCH_SIZE, shuffle=False)

        # 评估置换后的准确率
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

    # 计算p值
    p_value = np.mean(np.array(permutation_accs) >= original_acc)

    # 保存结果
    perm_results = {
        "原始准确率": original_acc,
        "置换平均准确率": np.mean(permutation_accs),
        "p值": p_value,
        "置换次数": n_permutations
    }

    perm_path = os.path.join(SAVE_DIR, "statistics", "permutation_test_results.txt")
    with open(perm_path, "w") as f:
        for key, value in perm_results.items():
            f.write(f"{key}: {value:.4f}\n" if isinstance(value, float) else f"{key}: {value}\n")

    # 绘制置换分布
    plt.figure(figsize=(10, 6))
    sns.histplot(permutation_accs, kde=True, label='置换准确率分布')
    plt.axvline(x=original_acc, color='r', linestyle='--', label=f'原始准确率: {original_acc:.4f}')
    plt.xlabel('准确率')
    plt.ylabel('频数')
    plt.title(f'置换检验结果 (p={p_value:.4f})')
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(SAVE_DIR, "visualizations", "permutation_test_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"置换检验结果已保存至: {perm_path}")
    return p_value


def evaluate_model_predictions(model, features, labels):
    """辅助函数：获取模型预测结果"""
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
    """分析模型关注的重要脑区"""
    print("执行特征重要性分析...")

    model.to(DEVICE)
    model.eval()

    # 为每个脑区计算重要性分数（通过梯度）
    importance_scores = np.zeros(N_REGIONS)

    # 获取一些测试样本
    test_samples = []
    for batch in test_loader:
        features, _, _ = batch
        test_samples.append(features)
        if len(test_samples) * BATCH_SIZE >= 100:  # 限制样本数量以提高效率
            break
    test_samples = torch.cat(test_samples, dim=0)[:100]  # 取前100个样本
    test_samples = test_samples.to(DEVICE)
    test_samples.requires_grad_(True)

    # 计算梯度
    outputs = model(test_samples)
    loss = outputs.mean()
    loss.backward()

    # 计算每个脑区的平均梯度幅度作为重要性分数
    gradients = test_samples.grad.data.abs().cpu().numpy()
    importance_scores = np.mean(gradients, axis=(0, 2))  # 平均所有样本和时间点

    # 创建结果DataFrame
    importance_df = pd.DataFrame({
        "脑区ID": range(1, N_REGIONS + 1),
        "脑区名称": [AAL116_REGIONS[i]["name"] for i in range(1, N_REGIONS + 1)],
        "重要性分数": importance_scores
    })

    # 排序并保存
    importance_df = importance_df.sort_values("重要性分数", ascending=False)
    importance_path = os.path.join(SAVE_DIR, "statistics", "feature_importance.csv")
    importance_df.to_csv(importance_path, index=False, encoding="utf-8-sig")

    # 可视化前N个重要脑区
    top_regions = importance_df.head(top_n)
    plt.figure(figsize=(12, 8))
    sns.barplot(x="重要性分数", y="脑区名称", data=top_regions)
    plt.title(f'模型最重要的{top_n}个脑区')
    plt.tight_layout()

    save_path = os.path.join(SAVE_DIR, "visualizations", "feature_importance.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"特征重要性分析结果已保存至: {importance_path}")


# ====================== 6. 可视化功能模块 ========================
def plot_feature_distribution(features, labels, n_regions=10):
    """绘制前n个脑区的特征分布"""
    plt.figure(figsize=(15, 10))
    region_names = [AAL116_REGIONS[i + 1]["name"] for i in range(n_regions)]

    for i in range(n_regions):
        plt.subplot(2, 5, i + 1)
        sns.kdeplot(features[labels == 0, i, :].flatten(), label='Session 1', fill=True)
        sns.kdeplot(features[labels == 1, i, :].flatten(), label='Session 2', fill=True)
        plt.title(f"{region_names[i]}")
        plt.xlabel("信号强度")
        if i == 0:
            plt.legend()

    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "feature_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"特征分布可视化已保存至: {save_path}")


def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
    """绘制训练和验证损失及准确率曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 损失曲线
    ax1.plot(train_losses, label='训练损失')
    ax1.plot(val_losses, label='验证损失')
    ax1.set_title('训练和验证损失')
    ax1.set_xlabel('轮次')
    ax1.set_ylabel('损失值')
    ax1.legend()
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.grid(alpha=0.3)

    # 准确率曲线
    ax2.plot(train_accs, label='训练准确率')
    ax2.plot(val_accs, label='验证准确率')
    ax2.set_title('训练和验证准确率')
    ax2.set_xlabel('轮次')
    ax2.set_ylabel('准确率')
    ax2.legend()
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "training_curves.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"训练曲线可视化已保存至: {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names=['Session 1', 'Session 2']):
    """绘制混淆矩阵热图"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, "visualizations", "confusion_matrix.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"混淆矩阵可视化已保存至: {save_path}")

# ====================== 7. 主函数 ========================
def main():
    # 先声明全局变量，再使用
    global BASE_PATH, SESSION1_PATH, SESSION2_PATH, T1_PATH

    parser = argparse.ArgumentParser(description='AAL脑区基于Conformer的fMRI数据分析')
    # 使用已经声明的全局变量作为默认值
    parser.add_argument('--base_path', type=str, default=BASE_PATH, help='数据根路径')
    parser.add_argument('--max_subjects', type=int, default=None, help='最大被试数量')
    parser.add_argument('--force_preprocess', action='store_true', help='强制重新预处理')
    args = parser.parse_args()

    # 更新全局路径
    BASE_PATH = args.base_path
    SESSION1_PATH = os.path.join(BASE_PATH, "FunImg")
    SESSION2_PATH = os.path.join(BASE_PATH, "S2_FunImg")
    T1_PATH = os.path.join(BASE_PATH, "T1Img")

    # 获取被试ID
    subject_ids = get_subject_ids(args.max_subjects)
    print("subjects to process",subject_ids)

    # 准备数据集（带配对信息）
    features, labels, subject_ids_all = prepare_dataset(subject_ids, args.force_preprocess)
    print("subject_ids_all",subject_ids_all)

    # 考虑配对设计的数据划分
    (train_features, train_labels), (val_features, val_labels), (test_features, test_labels) = \
        split_dataset_with_paired_design(features, labels, subject_ids_all)

    # 创建数据集和数据加载器
    train_dataset = AAL_FMRI_Dataset(train_features, train_labels,
                                     subject_ids_all[np.isin(subject_ids_all, np.unique(train_labels))])
    val_dataset = AAL_FMRI_Dataset(val_features, val_labels,
                                   subject_ids_all[np.isin(subject_ids_all, np.unique(val_labels))])
    test_dataset = AAL_FMRI_Dataset(test_features, test_labels,
                                    subject_ids_all[np.isin(subject_ids_all, np.unique(test_labels))])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 初始化模型、损失函数和优化器
    model = AAL_Conformer()
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 训练模型
    print("开始训练模型...")
    model = train_model(model, train_loader, val_loader, criterion, optimizer)

    # 保存模型
    model_path = os.path.join(SAVE_DIR, "models", "aal_conformer_best.pth")
    torch.save(model.state_dict(), model_path)
    print(f"最佳模型已保存至: {model_path}")

    # 评估模型
    print("开始评估模型...")
    evaluate_model(model, test_loader)

    # 特征重要性分析
    run_feature_importance_analysis(model, test_loader)

    print("所有分析完成！")


if __name__ == "__main__":
    main()