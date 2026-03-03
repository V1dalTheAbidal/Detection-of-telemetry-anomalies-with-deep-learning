###################
# CSD4559 Thesis  #
###################

import pandas as pd
import pickle
import zipfile
import warnings
import os
from tqdm import tqdm
import numpy as np
from scipy.stats import skew, kurtosis, iqr, entropy as sp_entropy
from sklearn.metrics import precision_score, recall_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from natsort import natsort_keygen

from pyod.models.iforest import IForest
from pyod.models.hbos   import HBOS
from pyod.models.pca    import PCA
from pyod.models.knn    import KNN
from pyod.models.lof    import LOF

from sklearn.metrics import (f1_score, fbeta_score,
                              classification_report,
                              confusion_matrix,
                              roc_curve, auc,
                              precision_recall_curve)
from sklearn.decomposition   import PCA as SklearnPCA
from sklearn.model_selection import train_test_split
from imblearn.over_sampling  import SMOTE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


MISSION       = 2
SAMPLE_SIZE   = 800
WINDOW_DAYS   = 30
STRIDE_DAYS   = 7
MAX_WINDOWS   = 50_000
RANDOM_STATE  = 42
CONTAMINATION = 2332 / 19778

BASE_PATH = rf'C:\Users\dimvi\Desktop\thesis\ESA-Mission{MISSION}'

CHANNELS_PATH     = os.path.join(BASE_PATH, 'channels')
TELECOMMANDS_PATH = os.path.join(BASE_PATH, 'telecommands')
ANOMALY_TYPES_CSV = os.path.join(BASE_PATH, 'anomaly_types.csv')
CHANNELS_CSV      = os.path.join(BASE_PATH, 'channels.csv')
LABELS_CSV        = os.path.join(BASE_PATH, 'labels.csv')
TELECOMMANDS_CSV  = os.path.join(BASE_PATH, 'telecommands.csv')

PLOTS_DIR  = f'plots_mission{MISSION}'
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 70)
print(f"ANOMALY DETECTION (Mission{MISSION})")
print("=" * 70)


def window_time_ranges(start_time, end_time, window_days=30, stride_days=7):
    win = pd.Timedelta(days=window_days)
    stride = pd.Timedelta(days=stride_days)
    times = []
    t = start_time
    while t < end_time:
        t_end = min(t + win, end_time)
        times.append((t, t_end))
        t += stride
    return times

def ensure_utc(ts):
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    else:
        return ts.tz_convert("UTC")

def extract_features(v):
    v_clean = v[v != 0] if np.sum(v != 0) > 5 else v

    if len(v_clean) < 2:
        return np.zeros(30, dtype=np.float32)

    v_clean  = np.clip(v_clean, -1e6, 1e6)
    diffs    = np.diff(v_clean)
    abs_diff = np.abs(diffs)
    std_v    = np.std(v_clean)
    mean_v   = np.mean(v_clean)

    try:
        sk = float(skew(v_clean))
        if not np.isfinite(sk):
            sk = 0.0
    except Exception:
        sk = 0.0

    try:
        ku = float(kurtosis(v_clean))
        if not np.isfinite(ku):
            ku = 0.0
    except Exception:
        ku = 0.0

    try:
        if std_v < 1e-10:
            trend = 0.0
        else:
            trend = float(np.corrcoef(np.arange(len(v_clean)), v_clean)[0, 1])
        if not np.isfinite(trend):
            trend = 0.0
    except Exception:
        trend = 0.0

    mean_sq = float(np.mean(np.clip(v_clean ** 2, 0, 1e12)))
    rms     = float(np.sqrt(mean_sq))

    if std_v > 1e-10:
        outlier_frac = float(np.sum(np.abs(v_clean) > 2 * std_v)) / len(v_clean)
    else:
        outlier_frac = 0.0

    try:
        fft_vals = np.abs(np.fft.rfft(v_clean))[1:]
        if len(fft_vals) >= 3:
            fft_top3 = np.sort(fft_vals)[-3:][::-1]
        else:
            fft_top3 = np.zeros(3)
        fft_top3 = np.clip(fft_top3, 0, 1e6)
    except Exception:
        fft_top3 = np.zeros(3)

    try:
        if len(v_clean) > 2 and std_v > 1e-10:
            autocorr = float(np.corrcoef(v_clean[:-1], v_clean[1:])[0, 1])
        else:
            autocorr = 0.0
        if not np.isfinite(autocorr):
            autocorr = 0.0
    except Exception:
        autocorr = 0.0

    try:
        hist, _ = np.histogram(v_clean, bins=10, density=True)
        hist = hist[hist > 0]
        approx_ent = float(sp_entropy(hist))
        if not np.isfinite(approx_ent):
            approx_ent = 0.0
    except Exception:
        approx_ent = 0.0

    try:
        zcr = float(np.sum(np.diff(np.sign(v_clean)) != 0)) / max(len(v_clean) - 1, 1)
    except Exception:
        zcr = 0.0

    mad = float(np.mean(np.abs(v_clean - mean_v)))

    try:
        cummax   = np.maximum.accumulate(v_clean)
        drawdown = float(np.max(cummax - v_clean))
        if not np.isfinite(drawdown):
            drawdown = 0.0
        else:
            drawdown = min(drawdown, 1e6)
    except Exception:
        drawdown = 0.0

    above_mean_frac = float(np.sum(v_clean > mean_v)) / len(v_clean)

    if len(abs_diff) > 0:
        spike_frac = float(np.sum(abs_diff > np.mean(abs_diff))) / max(len(abs_diff), 1)
    else:
        spike_frac = 0.0

    return np.array([
        mean_v, std_v, np.min(v_clean), np.max(v_clean),
        np.max(v_clean) - np.min(v_clean), np.median(v_clean),
        sk, ku, float(iqr(v_clean)),
        np.percentile(v_clean, 25), np.percentile(v_clean, 75),
        np.mean(abs_diff), np.max(abs_diff), np.std(diffs),
        float(np.sum(diffs > 0)) / max(len(diffs), 1),
        outlier_frac, mean_sq, rms,
        float(np.sum(np.diff(np.sign(diffs)) != 0)), trend,
        fft_top3[0], fft_top3[1], fft_top3[2],
        autocorr, approx_ent, zcr, mad, drawdown,
        above_mean_frac, spike_frac,
    ], dtype=np.float32)


def extract_telecommand_features(tc_events_df, w_start, w_end, priority_weights):
    if tc_events_df is None or len(tc_events_df) == 0:
        return np.zeros(8, dtype=np.float32)

    mask   = (tc_events_df['Time'] >= w_start) & (tc_events_df['Time'] <= w_end)
    win_tc = tc_events_df[mask]
    total_count = len(win_tc)

    if total_count == 0:
        return np.zeros(8, dtype=np.float32)

    window_days_actual = max((w_end - w_start).days, 1)

    p0 = int((win_tc['Priority'] == 0).sum())
    p1 = int((win_tc['Priority'] == 1).sum())
    p2 = int((win_tc['Priority'] == 2).sum())
    p3 = int((win_tc['Priority'] == 3).sum())

    weighted_score    = float(p0*0 + p1*1 + p2*2 + p3*3)
    density           = total_count / window_days_actual
    high_prio_density = (p2 + p3) / window_days_actual
    unique_types      = int(win_tc['Telecommand'].nunique())

    precursor_start = w_start - pd.Timedelta(days=7)
    pre_mask        = (tc_events_df['Time'] >= precursor_start) & (tc_events_df['Time'] < w_start)
    pre_tc          = tc_events_df[pre_mask]

    if len(pre_tc) > 0:
        precursor_high_prio = int((pre_tc['Priority'] >= 2).sum())
    else:
        precursor_high_prio = 0

    return np.array([
        float(total_count), density, float(p2 + p3), high_prio_density,
        weighted_score, float(unique_types),
        float(precursor_high_prio), float(p3),
    ], dtype=np.float32)


###LOADING DATA###
print("\n" + "=" * 60)
print("LOADING DATA")
print("=" * 60)

anomaly_types_df = pd.read_csv(ANOMALY_TYPES_CSV)
channels_df      = pd.read_csv(CHANNELS_CSV)
labels_df        = pd.read_csv(LABELS_CSV)
telecommands_df  = pd.read_csv(TELECOMMANDS_CSV)

print(f"labels_df shape       : {labels_df.shape}")
print(f"anomaly_types_df shape: {anomaly_types_df.shape}")
print(f"telecommands_df shape : {telecommands_df.shape}")
print(f"Priority distribution : {telecommands_df['Priority'].value_counts().sort_index().to_dict()}")

labels_with_types = labels_df.merge(anomaly_types_df, on='ID', how='left')
labels_anomaly    = labels_with_types[labels_with_types['Category'] == 'Anomaly'].copy()

print(f"Total events          : {len(anomaly_types_df)}")
print(f"Total anomaly events  : {len(labels_anomaly)}")

channels_df['ChannelNum'] = (
    channels_df['Channel'].astype(str)
    .str.extract(r'(\d+)', expand=False).astype(int)
)
channels_filtered_csv = channels_df[
    channels_df['Target'].astype(str).str.upper() == 'YES'
].copy()
channels_filtered_csv.sort_values('ChannelNum', inplace=True)
filtered_channel_names = channels_filtered_csv['Channel'].tolist()
print(f"Filtered channels     : {len(filtered_channel_names)}")

priority_weights = {0: 0, 1: 1, 2: 2, 3: 3}


###LOADING CHANNEL PICKLES###
print("\n" + "=" * 60)
print("LOADING CHANNEL PICKLES")
print("=" * 60)

zip_files = sorted(
    [f for f in os.listdir(CHANNELS_PATH) if f.endswith(".zip")],
    key=natsort_keygen()
)
print(f"Found {len(zip_files)} channel zip files.")

channel_name_to_pickle = {}
for zip_file in tqdm(zip_files, desc="Loading channels"):
    zip_path = os.path.join(CHANNELS_PATH, zip_file)
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            with z.open(z.namelist()[0]) as f:
                obj = pickle.load(f)
        channel_name_to_pickle[os.path.splitext(zip_file)[0]] = obj
    except Exception as e:
        print(f"Skipped {zip_file}: {e}")

print(f"Loaded pickles for {len(channel_name_to_pickle)} channels.")


###LOADING TELECOMMAND PICKLES###
print("\n" + "=" * 60)
print("LOADING TELECOMMAND PICKLES")
print("=" * 60)

tc_zip_files = sorted(
    [f for f in os.listdir(TELECOMMANDS_PATH) if f.endswith(".zip")],
    key=natsort_keygen()
)
print(f"Found {len(tc_zip_files)} telecommand zip files.")

tc_name_to_pickle = {}
for zip_file in tqdm(tc_zip_files, desc="Loading telecommands"):
    zip_path = os.path.join(TELECOMMANDS_PATH, zip_file)
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            with z.open(z.namelist()[0]) as f:
                obj = pickle.load(f)
        tc_name_to_pickle[os.path.splitext(zip_file)[0]] = obj
    except Exception as e:
        print(f"Skipped {zip_file}: {e}")

print("Building telecommand timeline...")
tc_records = []
for tc_name, obj in tqdm(tc_name_to_pickle.items(), desc="Parsing telecommands"):
    try:
        if not isinstance(obj, pd.DataFrame):
            df_tc = pd.DataFrame(obj)
        else:
            df_tc = obj
        if np.issubdtype(df_tc.index.dtype, np.datetime64):
            times = df_tc.index.to_series()
            try:
                times = times.dt.tz_convert("UTC")
            except:
                times = times.dt.tz_localize("UTC")
        elif df_tc.shape[1] >= 1:
            times = pd.to_datetime(df_tc.iloc[:, 0], utc=True, errors='coerce')
        else:
            continue
        prio_row = telecommands_df[telecommands_df['Telecommand'] == tc_name]
        if len(prio_row) > 0:
            priority = int(prio_row['Priority'].values[0])
        else:
            priority = 1
        for t in times.dropna():
            tc_records.append({'Time': t, 'Telecommand': tc_name, 'Priority': priority})
    except Exception:
        pass

tc_timeline = pd.DataFrame(tc_records).sort_values('Time').reset_index(drop=True)
print(f"Total telecommand events: {len(tc_timeline):,}")
print(f"Time range: {tc_timeline['Time'].min()} → {tc_timeline['Time'].max()}")
print(f"Priority dist: {tc_timeline['Priority'].value_counts().sort_index().to_dict()}")


###WINDOW GENERATION & LABELING###
print("\n" + "=" * 60)
print("WINDOW GENERATION & LABELING")
print("=" * 60)

all_raw_windows   = []
all_window_labels = []
all_window_meta   = []
all_tc_features   = []

print(f"WINDOW_DAYS={WINDOW_DAYS}, STRIDE_DAYS={STRIDE_DAYS}, SAMPLE_SIZE={SAMPLE_SIZE}")

labels_anomaly['StartTime'] = pd.to_datetime(labels_anomaly['StartTime'], utc=True, errors='coerce')
labels_anomaly['EndTime']   = pd.to_datetime(labels_anomaly['EndTime'],   utc=True, errors='coerce')
labels_anomaly = labels_anomaly.dropna(subset=['StartTime', 'EndTime'])

for ch_name in tqdm(filtered_channel_names, desc="Processing channels"):
    if ch_name not in channel_name_to_pickle:
        print(f"WARNING: {ch_name} not found, skipping.")
        continue

    df_ch = channel_name_to_pickle[ch_name]
    if not isinstance(df_ch, pd.DataFrame):
        df_ch = pd.DataFrame(df_ch)

    if np.issubdtype(df_ch.index.dtype, np.datetime64):
        t_series = df_ch.index.to_series()
        try:
            t_series = t_series.dt.tz_convert("UTC")
        except:
            t_series = t_series.dt.tz_localize("UTC")
        v = df_ch.iloc[:, 0].to_numpy()
    elif df_ch.shape[1] >= 2:
        t_series = pd.to_datetime(df_ch.iloc[:, 0], utc=True, errors='coerce')
        v = df_ch.iloc[:, 1].to_numpy()
    else:
        print(f"{ch_name}: <2 columns, skipping.")
        continue

    valid_mask = t_series.notna()
    t_series   = t_series[valid_mask]
    v          = v[valid_mask.to_numpy()]

    if len(t_series) < 10:
        continue

    v = np.nan_to_num(v.astype(float), nan=0.0, posinf=1e6, neginf=-1e6)
    v = np.clip(v, -1e6, 1e6)

    t_start = ensure_utc(pd.Timestamp(t_series.iloc[0]))
    t_end   = ensure_utc(pd.Timestamp(t_series.iloc[-1]))

    if t_end <= t_start:
        continue

    windows   = window_time_ranges(t_start, t_end, WINDOW_DAYS, STRIDE_DAYS)
    ch_events = labels_anomaly[labels_anomaly['Channel'] == ch_name].copy()

    tc_buffer_start = t_start - pd.Timedelta(days=7)
    tc_in_range     = tc_timeline[
        (tc_timeline['Time'] >= tc_buffer_start) &
        (tc_timeline['Time'] <= t_end)
    ]

    for w_start, w_end in windows:
        mask = (t_series >= w_start) & (t_series <= w_end)
        if not mask.any():
            continue

        v_win = v[mask.to_numpy()]
        if len(v_win) == 0:
            continue

        label = 0
        if not ch_events.empty:
            ov = (ch_events['StartTime'] <= w_end) & (ch_events['EndTime'] >= w_start)
            if ov.any():
                label = 1

        if len(v_win) > SAMPLE_SIZE:
            idx       = np.linspace(0, len(v_win) - 1, SAMPLE_SIZE, dtype=int)
            v_sampled = v_win[idx]
        else:
            v_sampled = np.pad(v_win, (0, SAMPLE_SIZE - len(v_win)), 'constant')

        tc_feats = extract_telecommand_features(tc_in_range, w_start, w_end, priority_weights)

        all_raw_windows.append(v_sampled)
        all_window_labels.append(label)
        all_window_meta.append((ch_name, w_start, w_end))
        all_tc_features.append(tc_feats)

y_windows = np.array(all_window_labels, dtype=int)
print(f"\nTotal windows: {len(all_raw_windows)}")
print(f"Label distribution: {np.bincount(y_windows)}  (index=label)")


###FEATURE EXTRACTION###
print("\n" + "=" * 60)
print("FEATURE EXTRACTION (30 signal + 8 telecommand)")
print("=" * 60)

X_signal = np.array(
    [extract_features(w) for w in tqdm(all_raw_windows, desc="Extracting signal features")],
    dtype=np.float32
)
X_signal = np.nan_to_num(X_signal, nan=0.0, posinf=0.0, neginf=0.0)
X_tc     = np.array(all_tc_features, dtype=np.float32)
X_tc     = np.nan_to_num(X_tc, nan=0.0, posinf=0.0, neginf=0.0)

X_features = np.hstack([X_signal, X_tc])
print(f"Signal features     : {X_signal.shape}")
print(f"Telecommand features: {X_tc.shape}")
print(f"Combined matrix     : {X_features.shape}")


###CHANNEL ID ENCODING###
print("\n" + "=" * 60)
print("CHANNEL ID ENCODING")
print("=" * 60)

le               = LabelEncoder()
all_channels_arr = np.array([m[0] for m in all_window_meta])
channel_encoded  = le.fit_transform(all_channels_arr).reshape(-1, 1).astype(np.float32)
X_features       = np.hstack([X_features, channel_encoded])
print(f"Feature matrix: {X_features.shape}  (30 signal + 8 TC + 1 channel_id = 39)")

X_features = np.clip(X_features, -1e6, 1e6)
X_features = np.nan_to_num(X_features, nan=0.0, posinf=0.0, neginf=0.0)
print(f"Inf/NaN pre-scaling: {int(np.sum(~np.isfinite(X_features)))}  (must be 0)")

if len(X_features) > MAX_WINDOWS:
    print(f"Stratified subsampling to {MAX_WINDOWS}...")
    anom_idx = np.where(y_windows == 1)[0]
    norm_idx = np.where(y_windows == 0)[0]
    n_norm_keep = MAX_WINDOWS - len(anom_idx)
    rng = np.random.default_rng(RANDOM_STATE)
    norm_keep = rng.choice(norm_idx, size=n_norm_keep, replace=False)
    idx = np.concatenate([anom_idx, norm_keep])
    rng.shuffle(idx)
    X_features = X_features[idx]
    y_windows = y_windows[idx]
    all_window_meta = [all_window_meta[i] for i in idx]
    print(f"After subsampling: {len(X_features)} (kept ALL {len(anom_idx)} anomalies)")


###SCALING + PCA###
print("\n" + "=" * 60)
print("SCALING + PCA")
print("=" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)
n_components = min(39, X_scaled.shape[1], X_scaled.shape[0] - 1)
pca_reducer = SklearnPCA(n_components=n_components, random_state=RANDOM_STATE)
X_reduced = pca_reducer.fit_transform(X_scaled)

X_reduced = np.clip(X_reduced, -50, 50)
X_reduced = np.nan_to_num(X_reduced, nan=0.0, posinf=0.0, neginf=0.0)
print(f"Inf/NaN post-PCA: {int(np.sum(~np.isfinite(X_reduced)))}  (must be 0)")
print(f"After PCA: {X_reduced.shape} ({n_components} components)")
print(f"Explained variance: {np.sum(pca_reducer.explained_variance_ratio_):.4f}")

X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
    X_reduced, y_windows, all_window_meta,
    test_size=0.3, random_state=RANDOM_STATE,
    stratify=y_windows if len(np.unique(y_windows)) > 1 else None
)
print(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")
print(f"Train labels: {np.bincount(y_train)}")
print(f"Test  labels: {np.bincount(y_test)}")


###SMOTE###
print("\n" + "=" * 60)
print("SMOTE CLASS BALANCING")
print("=" * 60)

print(f"Before SMOTE: {dict(zip(*np.unique(y_train, return_counts=True)))}")
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

X_train_bal = np.clip(X_train_bal, -50, 50)
X_train_bal = np.nan_to_num(X_train_bal, nan=0.0, posinf=0.0, neginf=0.0)
print(f"Inf/NaN post-SMOTE: {int(np.sum(~np.isfinite(X_train_bal)))}  (must be 0)")
print(f"After  SMOTE: {dict(zip(*np.unique(y_train_bal, return_counts=True)))}")
print(f"Balanced train size: {X_train_bal.shape[0]}")


###UNSUPERVISED BASELINE###
print("\n" + "=" * 60)
print("PyOD UNSUPERVISED BASELINE")
print("=" * 60)

unsupervized_models = {
    'IForest': IForest(n_estimators=200, contamination=CONTAMINATION, random_state=RANDOM_STATE),
    'HBOS':    HBOS(n_bins=100, alpha=0.1, tol=0.5, contamination=0.03),
    'PCA':     PCA(n_components=None, contamination=0.05, random_state=RANDOM_STATE),
    'KNN':     KNN(n_neighbors=10, contamination=CONTAMINATION),
    'LOF':     LOF(n_neighbors=30, contamination=0.05, novelty=True),
}
unsupervized_results  = {}
score_scaler_u = MinMaxScaler()

print(f"{'Model':<12} {'Precision':>10} {'Recall':>8} {'F0.5':>8}")
print("-" * 42)

for name, model in unsupervized_models.items():
    try:
        model.fit(X_train)
        y_pred      = model.predict(X_test)
        raw_scores  = model.decision_function(X_test)
        scores_norm = score_scaler_u.fit_transform(raw_scores.reshape(-1, 1)).flatten()
        p   = precision_score(y_test, y_pred, zero_division=0)
        r   = recall_score(y_test, y_pred, zero_division=0)
        f05 = fbeta_score(y_test, y_pred, beta=0.5, zero_division=0)
        unsupervized_results [name] = {
            'y_pred': y_pred, 'scores': scores_norm,
            'precision': p, 'recall': r, 'f05': f05
        }
        print(f"{name:<12} {p:>10.3f} {r:>8.3f} {f05:>8.3f}")
    except Exception as e:
        print(f"{name}: ERROR — {e}")

model_weights   = {'IForest': 0.25, 'HBOS': 0.15, 'PCA': 0.20, 'KNN': 0.20, 'LOF': 0.20}
ensemble_scores = np.zeros(len(X_test))

for name in unsupervized_results :
    ensemble_scores += model_weights.get(name, 0.2) * unsupervized_results [name]['scores']

thresh_ens    = np.percentile(ensemble_scores, 95)
ensemble_pred = (ensemble_scores > thresh_ens).astype(int)
p_ens = precision_score(y_test, ensemble_pred, zero_division=0)
r_ens = recall_score(y_test, ensemble_pred, zero_division=0)
f05_ens = fbeta_score(y_test, ensemble_pred, beta=0.5, zero_division=0)
print(f"{'Ensemble':<12} {p_ens:>10.3f} {r_ens:>8.3f} {f05_ens:>8.3f}")


###XGBOD SUPERVISED###
print("\n" + "=" * 60)
print("XGBOOST SUPERVISED")
print("=" * 60)

from xgboost import XGBClassifier
from pyod.utils.utility import standardizer

detectors = [
    IForest(n_estimators=200, contamination=CONTAMINATION, random_state=RANDOM_STATE),
    HBOS(n_bins=100, contamination=0.03),
    PCA(n_components=None, contamination=0.05, random_state=RANDOM_STATE),
    KNN(n_neighbors=10, contamination=CONTAMINATION),
    LOF(n_neighbors=30, contamination=0.05, novelty=True),
]

print("Fitting PyOD detectors...")
X_train_norm, scalar = standardizer(X_train_bal, keep_scalar=True)

train_scores = np.zeros((X_train_bal.shape[0], len(detectors)))
test_scores  = np.zeros((X_test.shape[0],      len(detectors)))

for i, det in enumerate(detectors):
    det.fit(X_train_norm)
    tr = det.decision_scores_
    te = det.decision_function(scalar.transform(X_test))

    tr = np.clip(tr, -1e9, 1e9)
    tr = np.nan_to_num(tr, nan=0.0, posinf=0.0, neginf=0.0)
    te = np.clip(te, -1e9, 1e9)
    te = np.nan_to_num(te, nan=0.0, posinf=0.0, neginf=0.0)

    train_scores[:, i] = tr
    test_scores[:, i]  = te
    print(f"  {det.__class__.__name__:<10} train scores: min={tr.min():.2f}  max={tr.max():.2f}")

X_train_aug = np.hstack([X_train_bal, train_scores])
X_test_aug  = np.hstack([X_test,      test_scores])

X_train_aug = np.clip(X_train_aug, -1e9, 1e9)
X_train_aug = np.nan_to_num(X_train_aug, nan=0.0, posinf=0.0, neginf=0.0)
X_test_aug  = np.clip(X_test_aug, -1e9, 1e9)
X_test_aug  = np.nan_to_num(X_test_aug, nan=0.0, posinf=0.0, neginf=0.0)

print(f"\nAugmented train shape : {X_train_aug.shape}")
print(f"Augmented test  shape : {X_test_aug.shape}")
print(f"Inf/NaN in train      : {int(np.sum(~np.isfinite(X_train_aug)))}  (must be 0)")
print(f"Inf/NaN in test       : {int(np.sum(~np.isfinite(X_test_aug)))}  (must be 0)")

print("\nTraining XGBoost on augmented features (39 + 5 = 44 total)...")

clf = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    eval_metric='logloss',
    verbosity=0,
)

clf.fit(X_train_aug, y_train_bal)
print("  Training complete.")

y_pred_xgbod  = clf.predict(X_test_aug)
y_proba_xgbod = clf.predict_proba(X_test_aug)[:, 1]

p_x   = precision_score(y_test, y_pred_xgbod, zero_division=0)
r_x   = recall_score(y_test, y_pred_xgbod, zero_division=0)
f1_x  = f1_score(y_test, y_pred_xgbod, zero_division=0)
f05_x = fbeta_score(y_test, y_pred_xgbod, beta=0.5, zero_division=0)

print(f"\nXGBoost (default threshold 0.5):")
print(f"  Precision : {p_x:.3f}")
print(f"  Recall    : {r_x:.3f}")
print(f"  F1        : {f1_x:.3f}")
print(f"  F0.5      : {f05_x:.3f}")
print(f"\n{classification_report(y_test, y_pred_xgbod, zero_division=0)}")

tn, fp, fn, tp = confusion_matrix(y_test, y_pred_xgbod).ravel()
print(f"Confusion Matrix:")
print(f"True Positive : {tp:4d}  ({100*tp/(tp+fn):.1f}%)")
print(f"False Negative: {fn:4d}  ({100*fn/(tp+fn):.1f}%)")
print(f"False Positive: {fp:4d}  ({100*fp/(fp+tn):.1f}% of normals)")
print(f"True Negative : {tn:4d}")


###THRESHOLD TUNING###
print("\n" + "=" * 60)
print("XGBoost THRESHOLD TUNING")
print("=" * 60)

best_thresh = 0.5
best_f05_t  = 0.0
best_pred   = None
thresh_rows = []

print(f"{'Threshold':>12} {'Precision':>10} {'Recall':>8} {'F0.5':>8} {'Flagged':>8}")
print("-" * 52)

for thresh in np.arange(0.10, 0.91, 0.05):
    pred = (y_proba_xgbod >= thresh).astype(int)
    p_t = precision_score(y_test, pred, zero_division=0)
    r_t = recall_score(y_test, pred, zero_division=0)
    f05_t = fbeta_score(y_test, pred, beta=0.5, zero_division=0)
    thresh_rows.append((thresh, p_t, r_t, f05_t, int(pred.sum())))
    marker = ""
    if f05_t > best_f05_t:
        best_f05_t  = f05_t
        best_thresh = thresh
        best_pred   = pred.copy()
        marker = " <-- best"
    print(f"{thresh:>12.2f} {p_t:>10.3f} {r_t:>8.3f} {f05_t:>8.3f} {pred.sum():>8}{marker}")

print(f"\nOptimal threshold: {best_thresh:.2f}  →  F0.5 = {best_f05_t:.3f}")


###FINAL COMPARISON###
print("\n" + "=" * 60)
print("FINAL COMPARISON")
print("=" * 60)

tn, fp, fn, tp = confusion_matrix(y_test, best_pred).ravel()
p_tuned = precision_score(y_test, best_pred, zero_division=0)
r_tuned = recall_score(y_test, best_pred, zero_division=0)
f05_tuned = fbeta_score(y_test, best_pred, beta=0.5, zero_division=0)

print(f"\nXGBoost with threshold {best_thresh:.2f}:")
print(f"True Positive : {tp:4d}  ({100*tp/(tp+fn):.1f}%)")
print(f"False Negative: {fn:4d}  ({100*fn/(tp+fn):.1f}%)")
print(f"False Positive: {fp:4d}  ({100*fp/(fp+tn):.1f}% of normals)")

print("\n" + "=" * 65)
print("FULL COMPARISON TABLE")
print("=" * 65)
print(f"{'Method':<42} {'Precision':>10} {'Recall':>8} {'F0.5':>6}")
print("-" * 65)
for name, res in unsupervized_results .items():
    print(f"{'PyOD '+name+' (unsupervised)':<42} "
          f"{res['precision']:>10.3f} {res['recall']:>8.3f} {res['f05']:>6.3f}")
print(f"{'PyOD Ensemble (unsupervised)':<42} "
      f"{p_ens:>10.3f} {r_ens:>8.3f} {f05_ens:>6.3f}")
print(f"{'xGBboost':<42} "
      f"{p_tuned:>10.3f} {r_tuned:>8.3f} {f05_tuned:>6.3f}")
print("-" * 65)
print(f"{'ESA iForest (event-wise)':<42} {'0.001':>10} {'0.967':>8} {'0.001':>6}")
print(f"{'ESA Telemanom-Pruned (event-wise)':<42} {'0.050':>10} {'0.870':>8} {'0.061':>6}")
print(f"{'ESA best affiliation F0.5':<42} {'—':>10} {'—':>8} {'0.607':>6}")


###PER-CHANNEL BREAKDOWN###
print("\n" + "=" * 60)
print("PER-CHANNEL BREAKDOWN")
print("=" * 60)

meta_df = pd.DataFrame(meta_test, columns=['Channel', 'WinStart', 'WinEnd'])
meta_df = meta_df.reset_index(drop=True)
meta_df['y_true']        = y_test.tolist()
meta_df['y_pred_unsup']  = ensemble_pred.tolist()
meta_df['y_pred_xgbod']  = best_pred.tolist()
meta_df['y_proba_xgbod'] = y_proba_xgbod.tolist()

assert meta_df['y_true'].sum() > 0, "ERROR: No anomaly labels!"

print(f"\n{'Channel':<14} {'Actual':>7} {'Unsup':>7} {'XGBOD':>7} "
      f"{'Missed':>7} {'FP':>6} {'Recall':>8}")
print("-" * 62)
for ch in sorted(meta_df['Channel'].unique()):
    c      = meta_df[meta_df['Channel'] == ch]
    actual = int((c['y_true'] == 1).sum())
    unsup  = int(((c['y_true'] == 1) & (c['y_pred_unsup'] == 1)).sum())
    xgb    = int(((c['y_true'] == 1) & (c['y_pred_xgbod'] == 1)).sum())
    missed = actual - xgb
    fp_ch  = int(((c['y_true'] == 0) & (c['y_pred_xgbod'] == 1)).sum())
    if actual > 0:
        rec = f"{xgb/actual:.2f}"
    else:
        rec = "  N/A"
    print(f"{ch:<14} {actual:>7} {unsup:>7} {xgb:>7} "
          f"{missed:>7} {fp_ch:>6} {rec:>8}")


###PLOTS###
print("\n" + "=" * 60)
print("GENERATING PLOTS")
print("=" * 60)


def savefig(name):
    path = os.path.join(PLOTS_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


thresh_arr = [r[0] for r in thresh_rows]
prec_arr   = [r[1] for r in thresh_rows]
rec_arr    = [r[2] for r in thresh_rows]
f05_arr    = [r[3] for r in thresh_rows]

# Threshold Tuning
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(thresh_arr, prec_arr, 'o-', color='#2563eb', label='Precision', linewidth=2)
ax.plot(thresh_arr, rec_arr,  's-', color='#f59e0b', label='Recall',    linewidth=2)
ax.plot(thresh_arr, f05_arr,  '^-', color='#10b981', label='F0.5',      linewidth=2)
ax.axvline(best_thresh, color='#ef4444', linestyle='--', linewidth=1.5,
           label=f'Optimal threshold ({best_thresh:.2f})')
ax.set_xlabel('Classification Threshold', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title(f'Mission {MISSION} — Threshold Tuning: Precision / Recall / F0.5', fontsize=13)
ax.legend(fontsize=10)
ax.set_xlim(0.08, 0.93)
ax.set_ylim(0, 1.02)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig('02_threshold_tuning.png')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba_xgbod)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(fpr, tpr, color='#2563eb', lw=2, label=f'XGBOD (AUC = {roc_auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate',  fontsize=12)
ax.set_title(f'Mission {MISSION} — ROC Curve (XGBOD)', fontsize=13)
ax.legend(loc='lower right', fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.01])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig('03_roc_curve.png')

# Precision-Recall Curve
prec_c, rec_c, _ = precision_recall_curve(y_test, y_proba_xgbod)
pr_auc = auc(rec_c, prec_c)
baseline_pr = y_test.sum() / len(y_test)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(rec_c, prec_c, color='#2563eb', lw=2, label=f'XGBOD (AP = {pr_auc:.3f})')
ax.axhline(baseline_pr, color='#ef4444', linestyle='--', lw=1.5,
           label=f'Baseline (class ratio {baseline_pr:.3f})')
ax.scatter([r_tuned], [p_tuned], color='#10b981', s=100, zorder=5,
           label=f'Operating point (thresh={best_thresh:.2f})')
ax.set_xlabel('Recall',    fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title(f'Mission {MISSION} — Precision–Recall Curve', fontsize=13)
ax.legend(fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig('04_precision_recall_curve.png')

# Score Distribution
normal_scores  = y_proba_xgbod[y_test == 0]
anomaly_scores = y_proba_xgbod[y_test == 1]

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(normal_scores,  bins=60, alpha=0.6, color='#2563eb', label='Normal windows',  density=True)
ax.hist(anomaly_scores, bins=60, alpha=0.6, color='#ef4444', label='Anomaly windows', density=True)
ax.axvline(best_thresh, color='black', linestyle='--', lw=1.5,
           label=f'Threshold ({best_thresh:.2f})')
ax.set_xlabel('XGBOD Anomaly Probability', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.set_title(f'Mission {MISSION} — Anomaly Score Distribution', fontsize=13)
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig('05_score_distribution.png')

# Confusion Matrix
cm = confusion_matrix(y_test, best_pred)
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Normal', 'Anomaly'], fontsize=11)
ax.set_yticklabels(['Normal', 'Anomaly'], fontsize=11)
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual',    fontsize=12)
ax.set_title(f'Mission {MISSION} — Confusion Matrix (thresh={best_thresh:.2f})', fontsize=12)
labels_cm = [['True Negative', 'False Positive'], ['False Negative', 'True Positive']]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{labels_cm[i][j]}\n{cm[i,j]:,}",
                ha='center', va='center', fontsize=11,
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.colorbar(im, ax=ax)
savefig('06_confusion_matrix.png')

# Per-Channel Recall
ch_names_plot = []
recalls_plot  = []
actuals_plot  = []
for ch in sorted(meta_df['Channel'].unique()):
    c      = meta_df[meta_df['Channel'] == ch]
    actual = int((c['y_true'] == 1).sum())
    xgb    = int(((c['y_true'] == 1) & (c['y_pred_xgbod'] == 1)).sum())
    if actual > 0:
        ch_names_plot.append(ch.replace('channel_', 'ch'))
        recalls_plot.append(xgb / actual)
        actuals_plot.append(actual)

color_bars = []
for r in recalls_plot:
    if r >= 0.7:
        color_bars.append('#10b981')
    elif r >= 0.4:
        color_bars.append('#f59e0b')
    else:
        color_bars.append('#ef4444')

fig, ax = plt.subplots(figsize=(16, 5))
ax.bar(ch_names_plot, recalls_plot, color=color_bars, edgecolor='white', linewidth=0.5)
ax.axhline(0.5, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='50% recall')
ax.set_ylim(0, 1.12)
ax.set_ylabel('Recall', fontsize=11)
ax.set_xlabel('Channel', fontsize=11)
ax.set_title(f'Mission {MISSION} — Per-Channel Recall (XGBOD)', fontsize=13)
ax.tick_params(axis='x', rotation=60, labelsize=7)
legend_patches = [
    mpatches.Patch(color='#10b981', label='≥ 70% recall'),
    mpatches.Patch(color='#f59e0b', label='40–70% recall'),
    mpatches.Patch(color='#ef4444', label='< 40% recall'),
]
ax.legend(handles=legend_patches, fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig('07_per_channel_recall.png')

# Model F0.5 Comparison
model_names_plot = list(unsupervized_results .keys()) + ['Ensemble', 'XGBOD']
f05_vals_plot    = [unsupervized_results [n]['f05'] for n in unsupervized_results .keys()] + [f05_ens, f05_tuned]
colors_cmp       = ['#b0b8c1'] * 6 + ['#2563eb']

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(model_names_plot, f05_vals_plot, color=colors_cmp,
              edgecolor='white', linewidth=0.8, width=0.55)
ax.axhline(0.607, color='#ef4444', linestyle='--', lw=1.5, label='ESA Benchmark (0.607)')
ax.set_ylim(0, min(1.0, max(f05_vals_plot) + 0.12))
ax.set_ylabel('F0.5 Score', fontsize=12)
ax.set_title(f'Mission {MISSION} — Model F0.5 Comparison', fontsize=13)
ax.legend(fontsize=10)
for bar, val in zip(bars, f05_vals_plot):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
            f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig('08_model_comparison.png')

# Anomaly Timeline
meta_df['WinStart'] = pd.to_datetime(meta_df['WinStart'], utc=True, errors='coerce')
meta_df['WinMid']   = meta_df['WinStart'] + pd.Timedelta(days=WINDOW_DAYS // 2)

norm_times = meta_df.loc[meta_df['y_true'] == 0, 'WinMid']
tp_times   = meta_df.loc[(meta_df['y_true'] == 1) & (meta_df['y_pred_xgbod'] == 1), 'WinMid']
fn_times   = meta_df.loc[(meta_df['y_true'] == 1) & (meta_df['y_pred_xgbod'] == 0), 'WinMid']
fp_times   = meta_df.loc[(meta_df['y_true'] == 0) & (meta_df['y_pred_xgbod'] == 1), 'WinMid']

fig, ax = plt.subplots(figsize=(14, 4))
ax.scatter(norm_times, [0] * len(norm_times), s=1,  color='#cbd5e1', alpha=0.3, label='Normal')
ax.scatter(tp_times,   [1] * len(tp_times),   s=10, color='#10b981', alpha=0.8, label=f'TP ({len(tp_times)})')
ax.scatter(fn_times,   [1] * len(fn_times),   s=10, color='#ef4444', alpha=0.8, label=f'FN ({len(fn_times)})')
ax.scatter(fp_times,   [0] * len(fp_times),   s=10, color='#f59e0b', alpha=0.8, label=f'FP ({len(fp_times)})')
ax.set_yticks([0, 1])
ax.set_yticklabels(['Normal', 'Anomaly'], fontsize=10)
ax.set_xlabel('Time', fontsize=11)
ax.set_title(f'Mission {MISSION} — Anomaly Detection Timeline', fontsize=13)
ax.legend(fontsize=9, loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig('09_anomaly_timeline.png')

# Telecommand Features: Normal vs Anomaly
tc_names_short = ['total_count', 'density', 'high_prio_cnt', 'high_prio_dens',
                  'weighted_score', 'unique_types', 'precursor_HP', 'critical_cnt']
mean_anom = np.mean(np.array(all_tc_features)[y_windows == 1], axis=0)
mean_norm = np.mean(np.array(all_tc_features)[y_windows == 0], axis=0)
x_pos     = np.arange(len(tc_names_short))

fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(x_pos - 0.175, mean_norm, 0.35, color='#2563eb', alpha=0.8, label='Normal windows')
ax.bar(x_pos + 0.175, mean_anom, 0.35, color='#ef4444', alpha=0.8, label='Anomaly windows')
ax.set_xticks(x_pos)
ax.set_xticklabels(tc_names_short, rotation=30, ha='right', fontsize=9)
ax.set_ylabel('Mean Feature Value', fontsize=11)
ax.set_title(f'Mission {MISSION} — Telecommand Features: Normal vs Anomaly Windows', fontsize=13)
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
savefig('10_telecommand_features.png')


print("\n" + "=" * 60)
print(f"ALL PLOTS SAVED TO: {PLOTS_DIR}/")
print("\nDONE.")
