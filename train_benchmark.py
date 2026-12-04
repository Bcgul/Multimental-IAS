#!/usr/bin/env python3
"""Benchmark for the MultiMental-IAS driver mental-state dataset.

Trains and evaluates unimodal encoders and fusion models on the six induced
conditions (Alerted, Distracted, Drowsy, Normal, Relaxed, Stressed) under one
protocol for all models. The default arguments reproduce the configuration
reported in the paper (arXiv:2611.02790); see README.md.

Preprocessing
  * Every CSV stream (telemetry, EEG, PPG) is interpolated onto a uniform 20 Hz
    grid using `time_s`, low-pass filtered (4th-order Butterworth, 4 Hz,
    zero-phase) and decimated to 10 Hz.
  * Windows of 10 s with a 5 s stride; each window carries the label of its trial.
  * Sequence inputs are z-scored with statistics of the training windows.
    Groups ending in `_dm` subtract each channel's mean per window first.
  * Video: grayscale frames extracted at 5 fps by scripts/prepare_video.py,
    resized to --video-size pixels; clips of 10 s subsampled by --video-tsub.

Protocols
  * within: chronological split of every trial. Windows entirely inside the
    first 70 % are used for training, 70-85 % for validation and the last 15 %
    for testing; windows crossing a boundary are discarded.
  * cross:  participant-disjoint folds (5-fold GroupKFold, or leave-one-subject-
    out with --cross loso). In each fold, three training participants are held
    out for validation.

Model selection
  * Hyperparameters of each encoder are selected on the within-subject
    validation split (seed 0). Every run keeps the checkpoint with the best
    validation macro-F1; the test split is evaluated once per run.
  * Stage 1 trains one encoder per input group (the unimodal results).
    Stage 2 freezes these encoders and trains a fusion head on their embeddings
    for each combination in FUSIONS; late fusion (averaged class probabilities)
    is reported as a training-free reference.

Runs are written to <out>/results/*.json and are skipped when they already
exist, so an interrupted benchmark resumes where it stopped.
"""
import argparse
import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

CLASSES = ["Alerted", "Distracted", "Drowsy", "Normal", "Relaxed", "Stressed"]

GRID_HZ = 20.0          # interpolation grid
LP_HZ = 4.0             # low-pass cut-off
FS = 10.0               # analysis rate after decimation
WIN, STRIDE = 10.0, 5.0 # window length and stride in seconds
SPLIT_B = (0.70, 0.85)  # within-subject split boundaries (fraction of trial duration)

VFPS = 5                # frame rate of the extracted video frames
RAW_SIZE = 64           # frame size written by scripts/prepare_video.py
EMB = 128               # embedding size of every encoder

TEL_DYN = ["speed", "acc_x", "acc_y", "acc_z", "yaw_rate", "pitch", "roll"]
TEL_CTX = ["traffic_density", "sun_altitude", "ambient_light", "snow"]
TEL_POS = ["x", "y", "z"]
EEG = ["TP9", "AF7", "AF8", "TP10"]
PPG = ["PPG1", "PPG2", "PPG3"]

# Stage-1 input groups. None = video.
GROUPS = {
    "tel":     TEL_DYN,                       # driving dynamics
    "tel_ctx": TEL_DYN + TEL_CTX,             # + scenario context channels
    "tel_all": TEL_DYN + TEL_CTX + TEL_POS,   # + map position
    "eeg":     EEG,
    "ppg":     PPG,
    "phys":    EEG + PPG,
    "eeg_dm":  EEG,                           # _dm: per-window channel mean removed
    "ppg_dm":  PPG,
    "phys_dm": EEG + PPG,
    "video":   None,
}

# Stage-2 fusion combinations of stage-1 encoders.
FUSIONS = {
    "tel+phys":          ["tel", "phys"],
    "tel+physdm":        ["tel", "phys_dm"],
    "tel+video":         ["tel", "video"],
    "phys+video":        ["phys", "video"],
    "tel+phys+video":    ["tel", "phys", "video"],
    "tel+physdm+video":  ["tel", "phys_dm", "video"],
    "telctx+phys+video": ["tel_ctx", "phys", "video"],
}


class RunLimitReached(Exception):
    pass


# ----------------------------------------------------------------------------- data
def resample(t, v, T):
    """Interpolate to GRID_HZ, low-pass at LP_HZ (zero phase) and decimate to FS."""
    g = np.arange(0, T, 1.0 / GRID_HZ)
    x = np.interp(g, t, v)
    b, a = butter(4, LP_HZ / (GRID_HZ / 2))
    if len(x) > 30:
        x = filtfilt(b, a, x)
    return x[::int(GRID_HZ / FS)][:int(np.ceil(T * FS))]


def numeric(df, col):
    return pd.to_numeric(df[col], errors="coerce").ffill().fillna(0).to_numpy(float)


def load_video_frames(frames_dir, key, cache, size):
    """Frames of one trial as a read-only uint8 array (N, size, size, 1), or None."""
    f = Path(frames_dir) / f"{key}.raw"
    if not f.exists() or f.stat().st_size == 0:
        return None
    cache.mkdir(parents=True, exist_ok=True)
    npy = cache / f"{key}_{size}g.npy"
    if not npy.exists():
        a = np.fromfile(f, np.uint8)
        a = a[: len(a) // (RAW_SIZE * RAW_SIZE) * RAW_SIZE * RAW_SIZE].reshape(-1, RAW_SIZE, RAW_SIZE)
        if size != RAW_SIZE:
            import cv2
            a = np.stack([cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA) for fr in a])
        np.save(npy, a[..., None])
    return np.load(npy, mmap_mode="r")


def load_trials(root, frames_dir, cache, video_size, max_per_class=None):
    """Read metadata.csv and all trial CSV files; returns a list of trial dicts."""
    meta = pd.read_csv(root / "metadata.csv", dtype={"participant": str, "condition": str, "trial": str})
    meta = meta[meta["condition"].isin(CLASSES)].reset_index(drop=True)
    if max_per_class:
        meta = meta.groupby("condition").head(max_per_class).reset_index(drop=True)
    trials = []
    for _, m in meta.iterrows():
        trial = f"{int(m.trial):02d}" if str(m.trial).isdigit() else str(m.trial)
        tdir = root / m.participant / m.condition / trial
        if not tdir.exists():
            trial = str(m.trial)
            tdir = root / m.participant / m.condition / trial
        streams = {k: pd.read_csv(tdir / f"{k}.csv") for k in ("data", "eeg", "ppg") if (tdir / f"{k}.csv").exists()}
        if not streams:
            continue
        T = min(float(df["time_s"].iloc[-1]) for df in streams.values())
        if T < WIN + 1:
            continue
        cols = {}
        if "data" in streams:
            d = streams["data"]
            if "yaw" in d:
                yaw = np.unwrap(np.deg2rad(d["yaw"].to_numpy(float)))
                dt = np.gradient(d["time_s"].to_numpy(float))
                d = d.assign(yaw_rate=np.rad2deg(np.gradient(yaw) / np.maximum(dt, 1e-3)))
            for c in TEL_DYN + TEL_CTX + TEL_POS:
                if c in d:
                    cols[c] = resample(d["time_s"].to_numpy(float), numeric(d, c), T)
        for k, names in (("eeg", EEG), ("ppg", PPG)):
            if k in streams:
                s = streams[k]
                for c in names:
                    if c in s:
                        cols[c] = resample(s["time_s"].to_numpy(float), numeric(s, c), T)
        key = f"{m.participant}_{m.condition}_{trial}"
        frames = load_video_frames(frames_dir, key, cache, video_size) if frames_dir else None
        trials.append(dict(pid=m.participant, cond=m.condition, trial=trial, T=T, cols=cols,
                           frames=frames, y=CLASSES.index(m.condition)))
    return trials


def make_windows(trials):
    """(trial index, start time, within-subject split or None) for every window."""
    W = []
    for ti, t in enumerate(trials):
        b1, b2 = SPLIT_B[0] * t["T"], SPLIT_B[1] * t["T"]
        s = 0.0
        while s + WIN <= t["T"] + 1e-6:
            e = s + WIN
            sp = "train" if e <= b1 else "val" if (s >= b1 and e <= b2) else "test" if s >= b2 else None
            W.append((ti, s, sp))
            s += STRIDE
    return W


def seq_tensor(trials, W, names):
    n = int(WIN * FS)
    X = np.zeros((len(W), n, len(names)), np.float32)
    for k, (ti, s, _) in enumerate(W):
        i0 = int(round(s * FS))
        for j, c in enumerate(names):
            v = trials[ti]["cols"].get(c)
            if v is not None:
                seg = v[i0:i0 + n]
                X[k, :len(seg), j] = seg
    return X


def clip_getter(trials, W, tsub):
    """Returns get(k) -> uint8 clip (frames, H, W, 1) of window k, or None without video.

    The videos cover the logged duration of each trial, so CSV time is mapped
    linearly onto video time.
    """
    n = int(WIN * VFPS)
    L = n // tsub

    def get(k):
        ti, s, _ = W[k]
        fr = trials[ti]["frames"]
        if fr is None or len(fr) == 0:
            return None
        scale = (len(fr) / VFPS) / trials[ti]["T"]
        i0 = int(round(s * scale * VFPS))
        clip = np.asarray(fr[i0:i0 + n])[::tsub]
        if len(clip) < L:
            if len(clip) == 0:
                return None
            clip = np.concatenate([clip, np.repeat(clip[-1:], L - len(clip), 0)])
        return clip
    return get


# ----------------------------------------------------------------------------- models
class TCNEncoder(nn.Module):
    """Four 1-D conv blocks (kernel 7, stride 2 after the first), mean+max pooling."""
    def __init__(self, cin, hidden=64, emb=EMB, dropout=0.3):
        super().__init__()
        layers, c = [], cin
        for i in range(4):
            layers += [nn.Conv1d(c, hidden, 7, padding=3, stride=1 if i == 0 else 2), nn.BatchNorm1d(hidden),
                       nn.ReLU(), nn.Dropout(dropout * 0.5)]
            c = hidden
        self.net = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, emb), nn.ReLU())

    def forward(self, x):                       # x: (B, T, C)
        h = self.net(x.transpose(1, 2))
        return self.proj(torch.cat([h.mean(2), h.amax(2)], 1))


class C3DEncoder(nn.Module):
    """Four 3-D conv blocks (width, 2w, 4w, 4w filters), max pooling, global average pooling."""
    def __init__(self, cin, emb=EMB, dropout=0.3, width=16):
        super().__init__()
        ch = [cin, width, 2 * width, 4 * width, 4 * width]
        layers = []
        for i in range(4):
            layers += [nn.Conv3d(ch[i], ch[i + 1], 3, padding=1), nn.BatchNorm3d(ch[i + 1]), nn.ReLU()]
            if i < 3:
                layers += [nn.MaxPool3d((1, 2, 2) if i == 0 else 2)]
        self.net = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(ch[-1], emb), nn.ReLU())

    def forward(self, x):                       # x: (B, C, T, H, W)
        return self.proj(self.net(x).mean((2, 3, 4)))


class Classifier(nn.Module):
    def __init__(self, enc, emb=EMB, ncls=len(CLASSES), dropout=0.3):
        super().__init__()
        self.enc = enc
        self.head = nn.Sequential(nn.Linear(emb, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, ncls))

    def forward(self, x):
        return self.head(self.enc(x))


class FusionHead(nn.Module):
    """MLP on concatenated embeddings; modality dropout zeroes whole embeddings in training."""
    def __init__(self, n_mod, emb=EMB, ncls=len(CLASSES), dropout=0.3, mod_drop=0.2):
        super().__init__()
        self.n_mod, self.mod_drop = n_mod, mod_drop
        self.net = nn.Sequential(nn.Linear(n_mod * emb, 256), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, ncls))

    def forward(self, embs):                    # list of (B, emb)
        if self.training and self.mod_drop > 0:
            B = embs[0].shape[0]
            keep = (torch.rand(B, self.n_mod, device=embs[0].device) > self.mod_drop).float()
            keep[keep.sum(1) == 0, 0] = 1.0     # keep at least one modality
            embs = [e * keep[:, i:i + 1] for i, e in enumerate(embs)]
        return self.net(torch.cat(embs, 1))


class FusionModel(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.h = head
        self.enc = None

    def forward(self, xb):
        return self.h(xb)


# ----------------------------------------------------------------------------- training
def pick_device(arg):
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def batches(idx, bs, shuffle, rng):
    idx = np.array(idx)
    if shuffle:
        idx = idx[rng.permutation(len(idx))]
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def class_weights(y):
    c = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = c.sum() / np.maximum(c, 1) / len(CLASSES)
    return torch.tensor(w, dtype=torch.float32)


def metrics(y, p):
    return dict(acc=float(accuracy_score(y, p)),
                f1=float(f1_score(y, p, average="macro", labels=range(len(CLASSES)))))


def train_model(model, fetch, y, tr, va, dev, hp, rng, max_epochs, patience, bs, log=None):
    """AdamW, class-weighted cross-entropy, LR halving on plateau, early stopping on val macro-F1."""
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp.get("wd", 1e-4))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    crit = nn.CrossEntropyLoss(weight=class_weights(y[tr]).to(dev))
    best, best_state, best_ep, wait = -1, None, 0, 0
    for ep in range(max_epochs):
        model.train()
        t0 = time.time()
        for b in batches(tr, bs, True, rng):
            xb = fetch(b, True)
            loss = crit(model(xb), torch.as_tensor(y[b], device=dev))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        pv = predict(model, fetch, va, dev, bs).argmax(1)
        f1 = f1_score(y[va], pv, average="macro", labels=range(len(CLASSES)))
        sched.step(f1)
        if log:
            log(f"    epoch {ep + 1:3d}  val F1 {f1:.4f}  ({time.time() - t0:.1f} s)")
        if f1 > best + 1e-4:
            best, best_ep, wait = f1, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return best, best_ep


@torch.no_grad()
def predict(model, fetch, idx, dev, bs, emb=False):
    """Class probabilities, or encoder embeddings with emb=True."""
    model.eval()
    out = []
    for b in batches(idx, bs, False, None):
        xb = fetch(b, False)
        out.append((model.enc(xb) if emb else F.softmax(model(xb), 1)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, EMB if emb else len(CLASSES)))


# ----------------------------------------------------------------------------- benchmark
class Benchmark:
    def __init__(self, a):
        self.a = a
        self.dev = pick_device(a.device)
        self.out = Path(a.out)
        (self.out / "results").mkdir(parents=True, exist_ok=True)
        self.logf = open(self.out / "log.txt", "a")
        self.log(f"device={self.dev}  torch={torch.__version__}")
        use_video = "video" in a.groups
        if use_video and not a.video_frames:
            raise SystemExit("The video group needs --video-frames (run scripts/prepare_video.py first) "
                             "or remove 'video' from --groups.")
        self.trials = load_trials(Path(a.data), Path(a.video_frames) if use_video else None,
                                  Path(a.cache or self.out / "video_cache"), a.video_size,
                                  3 if a.quick else None)
        self.W = make_windows(self.trials)
        self.y = np.array([self.trials[ti]["y"] for ti, _, _ in self.W])
        self.pid = np.array([self.trials[ti]["pid"] for ti, _, _ in self.W])
        self.tid = np.array([ti for ti, _, _ in self.W])
        self.split = np.array([sp for _, _, sp in self.W], dtype=object)
        self.seq = {g: seq_tensor(self.trials, self.W, cols) for g, cols in GROUPS.items() if cols and g in a.groups}
        for g in self.seq:
            if g.endswith("_dm"):
                self.seq[g] = self.seq[g] - self.seq[g].mean(1, keepdims=True)
        self.vget = clip_getter(self.trials, self.W, a.video_tsub) if use_video else None
        self.vok = np.array([self.vget(k) is not None for k in range(len(self.W))]) if use_video else None
        pd.DataFrame([dict(participant=t["pid"], condition=t["cond"], trial=t["trial"], duration_s=round(t["T"], 2),
                           video=t["frames"] is not None) for t in self.trials]
                     ).to_csv(self.out / "trials_used.csv", index=False)
        counts = {k: int(v) for k, v in pd.Series(self.split).value_counts().items()}
        self.log(f"{len(self.trials)} trials, {len({t['pid'] for t in self.trials})} participants, "
                 f"{len(self.W)} windows (within: {counts})")
        if any(counts.get(s, 0) == 0 for s in ("train", "val", "test")):
            raise SystemExit("The within-subject split has no training, validation or test windows "
                             "(hyperparameters are selected on its validation split).")

    def log(self, s):
        print(s, flush=True)
        self.logf.write(s + "\n")
        self.logf.flush()

    def folds(self, protocol):
        """Yields (fold name, train, validation, test) window indices."""
        idx = np.arange(len(self.W))
        if protocol == "within":
            yield "within", idx[self.split == "train"], idx[self.split == "val"], idx[self.split == "test"]
            return
        pids = np.array(sorted(set(self.pid)))
        if self.a.cross == "loso":
            splits = [(np.setdiff1d(pids, [p]), np.array([p])) for p in pids]
        else:
            gkf = GroupKFold(n_splits=min(5, len(pids)))
            splits = [(pids[i], pids[j]) for i, j in gkf.split(pids, groups=pids)]
        for k, (trp, tep) in enumerate(splits):
            rng = np.random.RandomState(100 + k)
            vap = rng.choice(trp, size=min(3, max(1, len(trp) // 5)), replace=False)
            trp = np.setdiff1d(trp, vap)
            yield f"fold{k}", idx[np.isin(self.pid, trp)], idx[np.isin(self.pid, vap)], idx[np.isin(self.pid, tep)]

    def fetcher(self, group, tr):
        """Batch loader for one input group; sequence inputs are z-scored with training statistics."""
        dev = self.dev
        if group == "video":
            n = int(WIN * VFPS) // self.a.video_tsub
            size = self.a.video_size

            def f(b, train):
                clips = [self.vget(k) for k in b]
                c = np.stack([x if x is not None else np.zeros((n, size, size, 1), np.uint8) for x in clips])
                x = torch.as_tensor(c, device=dev).float().div_(255.0).sub_(0.5).div_(0.25)
                if train:                       # random horizontal flip
                    flip = torch.rand(x.shape[0], device=dev) < 0.5
                    x[flip] = x[flip].flip(3)
                return x.permute(0, 4, 1, 2, 3).contiguous()
            return f
        X = self.seq[group]
        flat = X[tr].reshape(-1, X.shape[2])
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
        Xn = torch.as_tensor((X - mu) / sd, dtype=torch.float32)
        return lambda b, train: Xn[b].to(dev)

    def build(self, group, hp):
        if group == "video":
            enc = C3DEncoder(1, dropout=hp["dropout"], width=hp["width"])
        else:
            enc = TCNEncoder(len(GROUPS[group]), hidden=hp["hidden"], dropout=hp["dropout"])
        return Classifier(enc, dropout=hp["dropout"])

    def grid(self, group):
        if self.a.quick:
            return [dict(lr=1e-3, dropout=0.3, hidden=32, width=8)]
        if group == "video":
            return [dict(lr=lr, dropout=0.3, width=self.a.video_width) for lr in (1e-3, 3e-4)]
        return [dict(lr=lr, dropout=d, hidden=64) for lr, d in itertools.product([1e-3, 3e-4], [0.2, 0.5])]

    def limits(self, group):
        """(max epochs, early-stopping patience, batch size)."""
        if self.a.quick:
            return 2, 1, 16
        return (self.a.video_epochs, 5, self.a.video_bs) if group == "video" else (self.a.seq_epochs, 10, 64)

    def valid_idx(self, group, idx):
        return idx[self.vok[idx]] if group == "video" else idx

    def count_new_run(self, key):
        if (self.out / "results" / f"{key}.json").exists():
            return
        if self.a.max_runs and self.new_runs >= self.a.max_runs:
            raise RunLimitReached
        self.new_runs += 1

    # stage 0: hyperparameters on the within-subject validation split
    def select_hp(self, group):
        f = self.out / "results" / f"hp_{group}.json"
        if f.exists():
            return json.loads(f.read_text())["best"]
        _, tr, va, _ = next(self.folds("within"))
        tr, va = self.valid_idx(group, tr), self.valid_idx(group, va)
        fetch = self.fetcher(group, tr)
        ep, pat, bs = self.limits(group)
        res = []
        for hp in self.grid(group):
            torch.manual_seed(0)
            m = self.build(group, hp)
            vf1, be = train_model(m, fetch, self.y, tr, va, self.dev, hp, np.random.RandomState(0), ep, pat, bs)
            self.log(f"  hp {group} {hp} -> val F1 {vf1:.4f} (epoch {be})")
            res.append(dict(hp=hp, val_f1=vf1, epoch=be))
        best = max(res, key=lambda r: r["val_f1"])["hp"]
        f.write_text(json.dumps(dict(best=best, all=res), indent=1))
        return best

    # stage 1: unimodal encoders
    def run_unimodal(self, group, protocol, fold, tr, va, te, seed, hp):
        key = f"uni_{group}_{protocol}_{fold}_s{seed}"
        f = self.out / "results" / f"{key}.json"
        embf = self.out / "emb" / f"{key}.npz"
        if f.exists() and embf.exists():
            return json.loads(f.read_text())
        tr, va, te_v = self.valid_idx(group, tr), self.valid_idx(group, va), self.valid_idx(group, te)
        torch.manual_seed(seed)
        np.random.seed(seed)
        fetch = self.fetcher(group, tr)
        ep, pat, bs = self.limits(group)
        m = self.build(group, hp)
        t0 = time.time()
        vf1, be = train_model(m, fetch, self.y, tr, va, self.dev, hp, np.random.RandomState(seed), ep, pat, bs,
                              log=self.log if self.a.verbose else None)
        p = predict(m, fetch, te_v, self.dev, bs).argmax(1)
        r = dict(kind="unimodal", group=group, protocol=protocol, fold=fold, seed=seed, hp=hp,
                 best_epoch=be, val_f1=vf1, n_train=len(tr), n_val=len(va), n_test=len(te_v),
                 test=metrics(self.y[te_v], p), minutes=round((time.time() - t0) / 60, 2),
                 test_trials=self.tid[te_v].tolist(), test_y=self.y[te_v].tolist(), test_pred=p.tolist(),
                 report=classification_report(self.y[te_v], p, labels=range(len(CLASSES)), target_names=CLASSES,
                                              output_dict=True, zero_division=0),
                 confusion=confusion_matrix(self.y[te_v], p, labels=range(len(CLASSES))).tolist())
        # embeddings and probabilities of all windows for stage 2 (windows without video are flagged)
        allidx = np.arange(len(self.W))
        ok = self.vok if group == "video" else np.ones(len(self.W), bool)
        E = np.zeros((len(self.W), EMB), np.float32)
        P = np.full((len(self.W), len(CLASSES)), 1 / len(CLASSES), np.float32)
        E[allidx[ok]] = predict(m, fetch, allidx[ok], self.dev, bs, emb=True)
        P[allidx[ok]] = predict(m, fetch, allidx[ok], self.dev, bs)
        (self.out / "emb").mkdir(exist_ok=True)
        np.savez_compressed(embf, E=E, P=P, ok=ok)
        f.write_text(json.dumps(r))
        self.log(f"[{key}] val F1 {vf1:.4f} | test acc {r['test']['acc']:.4f} F1 {r['test']['f1']:.4f} "
                 f"({r['minutes']} min, epoch {be})")
        return r

    # stage 2: fusion head on frozen embeddings, plus late fusion
    def run_fusion(self, name, groups, protocol, fold, tr, va, te, seed):
        key = f"fus_{name}_{protocol}_{fold}_s{seed}"
        f = self.out / "results" / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        Z = [np.load(self.out / "emb" / f"uni_{g}_{protocol}_{fold}_s{seed}.npz") for g in groups]
        dev = self.dev
        embs = [torch.as_tensor(z["E"], device=dev) for z in Z]
        embs = [(e - e[tr].mean(0)) / (e[tr].std(0) + 1e-6) for e in embs]    # z-score on training windows
        okm = [torch.as_tensor(z["ok"], device=dev).float()[:, None] for z in Z]
        embs = [e * o for e, o in zip(embs, okm)]                              # missing modality -> zeros
        fetch = lambda b, train: [e[torch.as_tensor(b, device=dev)] for e in embs]
        if self.a.quick:
            grid = [dict(lr=1e-3, dropout=0.3, mod_drop=0.2)]
        else:
            grid = [dict(lr=lr, dropout=d, mod_drop=md)
                    for lr, d, md in itertools.product([1e-3, 3e-4], [0.3, 0.5], [0.0, 0.2])]
        best = None
        for hp in grid:                                                        # selected on validation
            torch.manual_seed(seed)
            w = FusionModel(FusionHead(len(groups), dropout=hp["dropout"], mod_drop=hp["mod_drop"]))
            vf1, be = train_model(w, fetch, self.y, tr, va, dev, hp, np.random.RandomState(seed),
                                  2 if self.a.quick else 100, 15, 128)
            if best is None or vf1 > best[0]:
                best = (vf1, be, hp, {k: v.clone() for k, v in w.state_dict().items()})
        vf1, be, hp, state = best
        w = FusionModel(FusionHead(len(groups), dropout=hp["dropout"], mod_drop=hp["mod_drop"]))
        w.load_state_dict(state)
        w.to(dev)
        p = predict(w, fetch, te, dev, 512).argmax(1)
        # late fusion: average of the unimodal class probabilities over available modalities
        P = sum(z["P"] * z["ok"][:, None] for z in Z) / np.maximum(sum(z["ok"][:, None] for z in Z), 1)
        pl = P[te].argmax(1)
        r = dict(kind="fusion", group=name, members=groups, protocol=protocol, fold=fold, seed=seed, hp=hp,
                 best_epoch=be, val_f1=vf1, n_test=len(te), test=metrics(self.y[te], p),
                 late_fusion_test=metrics(self.y[te], pl),
                 test_trials=self.tid[te].tolist(), test_y=self.y[te].tolist(), test_pred=p.tolist(),
                 report=classification_report(self.y[te], p, labels=range(len(CLASSES)), target_names=CLASSES,
                                              output_dict=True, zero_division=0),
                 confusion=confusion_matrix(self.y[te], p, labels=range(len(CLASSES))).tolist())
        f.write_text(json.dumps(r))
        self.log(f"[{key}] val F1 {vf1:.4f} | test acc {r['test']['acc']:.4f} F1 {r['test']['f1']:.4f} "
                 f"| late fusion F1 {r['late_fusion_test']['f1']:.4f}")
        return r

    def run(self):
        self.new_runs = 0
        try:
            self._run()
        except RunLimitReached:
            self.log(f"stopped after {self.new_runs} new runs (--max-runs); run the same command again to continue")
        summarize(self.out)

    def _run(self):
        hps = {}
        for g in self.a.groups:
            self.log(f"== hyperparameter search: {g}")
            hps[g] = self.select_hp(g)
            self.log(f"   selected {hps[g]}")
        for protocol in self.a.protocols:
            for fold, tr, va, te in self.folds(protocol):
                if min(len(tr), len(va), len(te)) == 0:
                    self.log(f"{protocol} {fold}: empty split (train {len(tr)}, val {len(va)}, "
                             f"test {len(te)}); skipped")
                    continue
                for seed in range(self.a.seeds if protocol == "within" else self.a.cross_seeds):
                    for g in self.a.groups:
                        if g == "video" and protocol == "cross" and not self.a.cross_video:
                            continue
                        self.count_new_run(f"uni_{g}_{protocol}_{fold}_s{seed}")
                        self.run_unimodal(g, protocol, fold, tr, va, te, seed, hps[g])
                    for name, members in FUSIONS.items():
                        if not all(m in self.a.groups for m in members):
                            continue
                        if "video" in members and protocol == "cross" and not self.a.cross_video:
                            continue
                        self.count_new_run(f"fus_{name}_{protocol}_{fold}_s{seed}")
                        self.run_fusion(name, members, protocol, fold, tr, va, te, seed)


# ----------------------------------------------------------------------------- summary
def trial_bootstrap(r, n=2000, seed=0):
    """95 % CI of test accuracy, resampling test trials (clusters of windows) with replacement."""
    rng = np.random.RandomState(seed)
    t = np.array(r["test_trials"])
    c = (np.array(r["test_y"]) == np.array(r["test_pred"])).astype(float)
    ut = np.unique(t)
    per = {u: (c[t == u].sum(), (t == u).sum()) for u in ut}
    accs = []
    for _ in range(n):
        s = rng.choice(ut, len(ut))
        accs.append(sum(per[u][0] for u in s) / sum(per[u][1] for u in s))
    return np.percentile(accs, [2.5, 97.5]).tolist()


def summarize(out):
    """Writes all_runs.csv (one row per run) and summary.csv / summary.md (mean and SD per model)."""
    out = Path(out)
    rs = [json.loads(p.read_text()) for p in sorted((out / "results").glob("*.json")) if not p.name.startswith("hp_")]
    if not rs:
        return
    df = pd.DataFrame([dict(kind=r["kind"], model=r["group"], protocol=r["protocol"], fold=r["fold"], seed=r["seed"],
                            acc=r["test"]["acc"], f1=r["test"]["f1"], val_f1=r["val_f1"],
                            late_f1=r.get("late_fusion_test", {}).get("f1", np.nan)) for r in rs])
    df.to_csv(out / "all_runs.csv", index=False)
    agg = df.groupby(["protocol", "kind", "model"]).agg(
        runs=("acc", "size"), acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"), late_f1_mean=("late_f1", "mean")).reset_index()
    ci = {(r["kind"], r["group"]): trial_bootstrap(r) for r in rs if r["protocol"] == "within" and r["seed"] == 0}
    agg["acc_ci95_seed0"] = [ci.get((k, m)) if p == "within" else None
                             for p, k, m in zip(agg.protocol, agg.kind, agg.model)]
    agg = agg.sort_values(["protocol", "f1_mean"], ascending=[True, False])
    agg.to_csv(out / "summary.csv", index=False)
    with open(out / "summary.md", "w") as f:
        try:
            f.write(agg.to_markdown(index=False, floatfmt=".4f") + "\n")
        except ImportError:
            f.write(agg.to_string(index=False) + "\n")
    print("\n" + agg.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", required=True, help="MultiMental-IAS release folder (contains metadata.csv)")
    ap.add_argument("--out", required=True, help="output folder; existing runs in it are skipped")
    ap.add_argument("--video-frames", default=None, help="folder with <participant>_<condition>_<trial>.raw "
                    "files written by scripts/prepare_video.py (required for the video group)")
    ap.add_argument("--cache", default=None, help="cache folder for resized video frames (None: <out>/video_cache)")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads (0: PyTorch default)")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS), help="stage-1 input groups")
    ap.add_argument("--protocols", nargs="+", default=["within", "cross"], choices=["within", "cross"])
    ap.add_argument("--cross", default="gkf5", choices=["gkf5", "loso"],
                    help="cross-subject folds: 5-fold GroupKFold or leave-one-subject-out")
    ap.add_argument("--cross-video", action=argparse.BooleanOptionalAction, default=True,
                    help="include video models in the cross-subject protocol")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per within-subject configuration")
    ap.add_argument("--cross-seeds", type=int, default=1, help="seeds per cross-subject fold")
    ap.add_argument("--seq-epochs", type=int, default=60, help="maximum epochs of the sequence encoders")
    ap.add_argument("--video-size", type=int, default=48, help="video frame size in pixels")
    ap.add_argument("--video-tsub", type=int, default=2, help="temporal subsampling of the 5 fps clips")
    ap.add_argument("--video-width", type=int, default=16, help="filters in the first 3-D conv block")
    ap.add_argument("--video-epochs", type=int, default=25, help="maximum epochs of the video encoder")
    ap.add_argument("--video-bs", type=int, default=16, help="batch size of the video encoder")
    ap.add_argument("--max-runs", type=int, default=0, help="stop after N new runs (0: no limit)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 trials per class, 2 epochs")
    ap.add_argument("--verbose", action="store_true", help="log every epoch")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild summary files from <out>/results")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.summary_only:
        summarize(a.out)
        return
    Benchmark(a).run()


if __name__ == "__main__":
    main()
