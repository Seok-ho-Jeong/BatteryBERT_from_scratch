import os, sys
from tqdm import tqdm
import numpy as np
import pandas as pd
import torch
import json
import random
import pickle
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    classification_report,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    confusion_matrix,
    auc
)
from sklearn import metrics

def tsne_save(args, emb_dict, s, alpha, same_num = False, pca_dim = 50, pref = "pre_test", data_type ="test", label_list = ["EV1", "EV2"]):
    """
    emb : tuple (emb_1, emb_2)
    """
    
    df_1 = pd.DataFrame()
    df_2 = pd.DataFrame()
    
    args.logger.info(f"[EMB Visualization;{pref}] PCA & t-SNE visualization ...")


    data_1_length, data_2_length = emb_dict[data_type]['length']

    data_1_emb, data_2_emb = emb_dict[data_type]['emb'][:data_1_length, :], emb_dict[data_type]['emb'][data_1_length:, :]
    
    if same_num:
        
        rng = random.Random(args.random_state)
        
        min_num = min(data_1_length, data_2_length)
        data_1_indice = rng.sample(list(np.arange(data_1_length)), min_num)
        data_2_indice = rng.sample(list(np.arange(data_2_length)), min_num)
        
        data_1_emb = np.array(data_1_emb[data_1_indice, :])
        data_2_emb = np.array(data_2_emb[data_2_indice, :])
        
        args.logger.info(f"same number used in t-SNE, the number of data {min_num}")
    
    emb_1 = np.concatenate([data_1_emb], axis=0)
    emb_2 = np.concatenate([data_2_emb], axis=0)
    
    emb_list = np.concatenate([emb_1, emb_2], axis=0)
    
    tsne_xy = fast_tsne(
        emb_list,
        pca_dim=50,
        seed=args.random_state,
    )

    # 서브셋만 결과 DF 만들어 시각화
    df_1["tsne_1"] = tsne_xy[:len(emb_1), 0] # tsne의 x값
    df_1["tsne_2"] = tsne_xy[:len(emb_1), 1] # tsne의 y값

    df_2["tsne_1"] = tsne_xy[len(emb_1):, 0] # tsne의 x값
    df_2["tsne_2"] = tsne_xy[len(emb_1):, 1] # tsne의 y값


    save_mean_dir = os.path.join(args.save_dir, "mean")
    os.makedirs(save_mean_dir, exist_ok=True)
 
    car_ids = [0,1]
    
    mean_visual(df_1, df_2, save_mean_dir, s = s, alpha = alpha, label_list = label_list, prefix=f"{pref}_{data_type}",)
    
    json_result = {
        "df_1" : df_1.to_dict(orient="records"), # (normal car) or car_id_1
        "df_2" : df_2.to_dict(orient="records"), # (abnormal car) or car_id_2
        "car_1" : car_ids[0],
        "car_2" : car_ids[1],
    }
    
    with open(os.path.join(args.save_result_dir, f"{pref}_tsne_proj.json"), "w") as f:
        json.dump(json_result, f, indent=2)
        

    y_all = np.concatenate([np.zeros(len(df_1)),np.ones(len(df_2))])
    
    result_save_path = args.save_result_dir
    
    # ---- Clustering metrics ----
    args.logger.info(f"[EMB METRICS;{pref}] metric calculation ...")
    cluster_metrics = embedding_cluster_metrics(
        emb_list,
        y_all,
        use_pca=True,
        pca_dim=pca_dim,
        whiten=True,
        random_state=args.random_state,
    )
  
    cluster_path = os.path.join(result_save_path, f"{pref}_cluster.json")
    
    
    args.logger.info(
            "[EMB METRICS] space=%s dim=%d | centroid_L2=%.4f | bhattacharyya=%.4f | silhouette=%.4f | davies_bouldin=%.4f | calinski_harabasz=%.4f | mahalanobis=%.4f | same_label_ratio=%.4f | mixing_score=%.4f\n",
            cluster_metrics["space"],
            cluster_metrics["dim_used"],
            cluster_metrics["centroid_l2"],
            cluster_metrics["bhattacharyya"],
            cluster_metrics["silhouette"],
            cluster_metrics["davies_bouldin"],
            cluster_metrics["calinski_harabasz"],
            cluster_metrics["mahalanobis"],
            cluster_metrics["same_label_ratio"],
            cluster_metrics["mixing_score"],
        )
    
    with open(cluster_path, "w") as f:
        json.dump(cluster_metrics, f, indent=2)


def embedding_cluster_metrics(
    emb, y, use_pca=True, pca_dim=50, whiten=True, random_state=42
):
    """
    emb: (N,D) 임베딩 (np.ndarray 또는 torch.Tensor)
    y  : (N,)   {0,1} 라벨 (정상=0, 이상=1)
    return dict: {'centroid_l2', 'bhattacharyya', 'silhouette', 'space', 'dim_used'}
    """
    # to numpy
    if hasattr(emb, "detach"):
        emb = emb.detach().cpu().numpy()
    X = np.asarray(emb, dtype=np.float32)
    y = np.asarray(y, dtype=int)

    classes = np.unique(y)
    if classes.size < 2:
        return {
            "centroid_l2": np.nan,
            "bhattacharyya": np.nan,
            "silhouette": np.nan,
            "davies_bouldin" : np.nan,
            "calinski_harabasz" : np.nan,
            "space": "N/A",
            "dim_used": 0,
            "note": "only one class present",
            "mahalanobis" : np.nan,
        }

    # (권장) PCA 축소 후 평가
    if use_pca:
        d = min(int(pca_dim), X.shape[1])
        X_eval = (
            PCA(
                n_components=d,
                svd_solver="randomized",
                whiten=whiten,
                random_state=random_state,
            )
            .fit_transform(X)
            .astype(np.float64)
        )
        space = "PCA"
    else:
        X_eval = X.astype(np.float64)
        space = "original"

    X0, X1 = X_eval[y == 0], X_eval[y == 1]

    # 1) 중심간 L2 거리 (라벨별 평균벡터 사용)
    mu0 = X0.mean(axis=0)
    mu1 = X1.mean(axis=0)
    centroid_l2 = float(np.linalg.norm(mu1 - mu0))

    # 2) Bhattacharyya 거리 (정규 가정)
    S0 = _safe_cov(X0)
    S1 = _safe_cov(X1)
    bhat, mahalanobis, log_det = _bhattacharyya_distance(mu0, S0, mu1, S1)

    # 3) Silhouette (라벨을 군집으로 간주)
    try:
        sil = float(silhouette_score(X_eval, y, metric="euclidean"))
        dav = float(davies_bouldin_score(X_eval, y))
        cal = float(calinski_harabasz_score(X_eval, y))
    except Exception:
        sil = np.nan
        dav = np.nan
        cal = np.nan

    return {
        "centroid_l2": centroid_l2,  # ↑ 클수록 두 군집이 멀다
        "bhattacharyya": bhat,  # ↑ 클수록 겹침이 적다
        "silhouette": sil,  # [-1,1], ↑ 클수록 좋다
        "davies_bouldin" : dav,
        "calinski_harabasz" : cal,
        "space": space,
        "dim_used": int(X_eval.shape[1]),
        "mahalanobis" : mahalanobis,
    }

def _bhattacharyya_distance(mu0, S0, mu1, S1):
    # D_B = 1/8 (d^T Σ^{-1} d) + 1/2 ln( det Σ / sqrt(det S0 det S1) ),  Σ=(S0+S1)/2
    S = 0.5 * (S0 + S1)
    d = (mu1 - mu0).astype(np.float64)
    # Mahalanobis term
    v = np.linalg.solve(S, d) # 시그마 역행렬을 직접 안 구해도 된다!
    term1 = 0.125 * float(d @ v)
    # log-det term
    signS, logdetS = np.linalg.slogdet(S)
    sign0, logdetS0 = np.linalg.slogdet(S0)
    sign1, logdetS1 = np.linalg.slogdet(S1)
    if (signS <= 0) or (sign0 <= 0) or (sign1 <= 0):
        return np.inf
    term2 = 0.5 * (logdetS - 0.5 * (logdetS0 + logdetS1))
    return float(term1 + term2), float(np.sqrt(8*term1)), term2

def _safe_cov(X, eps=1e-6):
    C = np.cov(X, rowvar=False)
    d = C.shape[0]
    return C + eps * np.eye(d, dtype=C.dtype)

def fast_tsne(emb, use_pca=True, pca_dim=50, seed=42):
    """
    emb: (N, D) float array
    y:   (N,)   int labels (stratified sampling용)
    return: idx_sub, tsne_xy (둘 다 서브셋만)
    """
    emb = np.asarray(emb, dtype=np.float32)
    # y = np.asarray(y)
    # idx = stratified_sample_idx(y, max_points=max_points, seed=seed)
    # emb_sub = emb[idx]

    # 1) PCA로 차원 축소(고차원일 때 속도/안정성 ↑)
    if use_pca and emb.shape[1] > pca_dim:
        pca = PCA(n_components=pca_dim, svd_solver="randomized", random_state=seed)
        X = pca.fit_transform(emb)
    else:
        X = emb

    # 2) t-SNE 하이퍼파라미터 (샘플 수에 안전하게 맞춤)
    n_sub = X.shape[0]
    # perplexity는 [2, n_sub-1] 범위로 안전 클리핑
    p = int(min(50, max(2, (n_sub - 1) // 3)))
    if p >= n_sub:
        p = n_sub - 1  # 최후 안전장치

    # 학습률: sklearn 권장 'auto'도 좋고, 숫자로 가면 아래처럼
    lr = max(200, n_sub / 12)

    tsne = TSNE(
        n_components=2,
        perplexity=p,
        learning_rate=lr,  # 또는 "auto"
        init="pca",
        metric="euclidean",
        max_iter=1000,  # 중요: n_iter가 아니라 max_iter
        random_state=seed,
        # method 기본값 'barnes_hut'
    )
    xy = tsne.fit_transform(X)
    # return idx, xy
    return xy

def mean_visual(df_1, df_2, save_dir, s = 8, alpha = 0.7, prefix=None, label_list = None, plot_center=False):

    if label_list is None:
        label_list = ["normal", "abnormal"]
    
    # 고정 스타일 (색/마커/투명도)
    C_NORMAL = "#1f77b4"  # tab:blue
    C_ABNORMAL = "#666666"  # tab:re
    M_NORMAL = "o"
    M_ABNORMAL = "^"
    S = s
    ALPHA = alpha

    def _scatter(ax, df, color, marker, label):
        if len(df) == 0:
            return
        ax.scatter(
            df["tsne_1"].values,
            df["tsne_2"].values,
            s=S,
            alpha=ALPHA,
            color=color,
            marker=marker,
            edgecolors="none",
            rasterized=True,
            label=f"{label}",
        )

    def _centroid(ax, df, color):
        """df가 비어있지 않으면 t-SNE 평면에서 중심을 진하게 표시"""
        if len(df) == 0:
            return None
        c = df[["tsne_1", "tsne_2"]].mean().to_numpy()
        ax.scatter(
            [c[0]],
            [c[1]],
            s=220,
            marker="*",
            c=color,
            edgecolors="k",
            linewidths=1.2,
            zorder=5,
        )
        return c

    # -------- 1) 두 패널 그림 --------
    plt.figure(figsize=(20, 10), dpi=220)
    plt.suptitle(
        "t-SNE visualization", fontsize=22, fontweight="bold"
    )

    # 좌: Normal만
    ax = plt.subplot(1, 2, 1)
    _scatter(ax, df_1, C_NORMAL, M_NORMAL,f"{label_list[0]}")
    if plot_center:
        _centroid(ax, df_1, C_NORMAL)  # ★ 중심 표시
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_title("df_1", fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE 1", fontsize=12)
    ax.set_ylabel("t-SNE 2", fontsize=12)
    ax.legend(loc="best", fontsize=11, frameon=True)

    # 우: Abnormal만
    ax = plt.subplot(1, 2, 2)
    _scatter(ax, df_2, C_ABNORMAL, M_ABNORMAL, f"{label_list[1]}")
    if plot_center:
        _centroid(ax, df_2, C_ABNORMAL)  # ★ 중심 표시
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_title("df_2", fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE 1", fontsize=12)
    ax.set_ylabel("t-SNE 2", fontsize=12)
    ax.legend(loc="best", fontsize=11, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(
        # os.path.join(save_dir, f"{prefix}_embedding_{car_1}_{car_2}.png"),
        os.path.join(save_dir, f"{prefix}_embedding.png"),
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.1,
    )
    plt.close("all")

    # -------- 2) 한 패널(둘 다 겹쳐서) --------
    plt.figure(figsize=(10, 8), dpi=220)
    ax = plt.gca()
    ax.set_title(f"t-SNE Embedding: {label_list[0]} vs {label_list[1]}", fontsize=18, weight="bold")

    _scatter(ax, df_1, C_NORMAL, M_NORMAL, f"{label_list[0]}")
    _scatter(ax, df_2, C_ABNORMAL, M_ABNORMAL, f"{label_list[1]}")

    # ★ 두 클래스 중심을 진하게 표시
    if plot_center:
        c0 = _centroid(ax, df_1, C_NORMAL)
        c1 = _centroid(ax, df_2, C_ABNORMAL)

    ax.set_xlabel("t-SNE 1", fontsize=14)
    ax.set_ylabel("t-SNE 2", fontsize=14)
    ax.grid(True, linewidth=0.3, alpha=0.5)

    leg = ax.legend(frameon=True, fontsize=12, markerscale=1.6)
    handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
    for h in handles:
        try:
            h.set_alpha(1.0)
            if hasattr(h, "set_sizes"):  # scatter legend
                h.set_sizes([40])
            elif hasattr(h, "set_markersize"):
                h.set_markersize(7)
        except Exception:
            pass
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}_embedding_total.png"), dpi=220)
    plt.close("all")
    
    

def get_fault_diagnosis(car_id, label, score):
    df = pd.DataFrame({
        "car": car_id,
        "label": label,
        "logits": score
    })
    
    df['car'] = df['car'].astype("int").astype("str")
    

    result = charge_to_car(df=df, threshold_n=0)
    _score = list(result['top_logits'])
    _label = []
    
    for each_car, each_label in zip(result['car'], result['label']):
        
        _label.append(int(each_label))
    
    print('---start(test)---')
    score_sorted_index = np.argsort(np.array(_score).astype(float))
    for i in score_sorted_index:
        print(_label[i], result['car'][i], _score[i])
    print('---end(test)---')
    print('len(_score)', len(_score))
    fpr, tpr, thresholds = metrics.roc_curve(_label, _score, pos_label=1)
    
    result_auc = auc(fpr, tpr)
    
    return result_auc
    
def charge_to_car(df, threshold_n=0,):
    
    result = []
    for car, group_df in df.groupby('car'):
        sorted_group = group_df.sort_values(by='logits', ascending=False)
        
        temp = sorted_group.values[:, -1].astype(float)
        idx = max(round(10 * len(temp)), 1)
        error = np.mean(temp[:idx])
        result.append([car, int(error > threshold_n), error, threshold_n, group_df.values[0, -2]])
        
    return pd.DataFrame(result, columns=['car', 'predict', 'top_logits', 'threshold_n', 'label'])