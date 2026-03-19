import pandas as pd
import os
from matplotlib import pyplot as plt
import matplotlib

matplotlib.use("Agg")  # GUI 백엔드 대신 non-GUI 백엔드 사용


def mean_visual(result_df, save_dir, prefix=None, cycle_list = None, tsne_data = None, tsne_index = None, plot_center=False):
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import pairwise_distances

    normal_df = result_df.loc[result_df["y_true"] == 0]
    abnormal_df = result_df.loc[result_df["y_true"] == 1]

    if cycle_list is not None:
        
        X1_index = np.where(result_df["y_true"] == 0)[0]
        X1 = tsne_data[X1_index]
        X1_cycle_list = np.array(cycle_list)[X1_index]

        X2_index = np.where(result_df["y_true"] != 0)[0]
        X2 = tsne_data[X2_index]
        X2_cycle_list = np.array(cycle_list)[X2_index]
        
        dist = pairwise_distances(X1, X2)
        
        pairs = []
        cycle_pairs = []
        for i in range(len(X1)):
            j = dist[i].argmin()  # X1[i]와 가장 가까운 X2[j]
            if dist[i, j] < 0.5:  # 임계값 조건
                pairs.append((X1[i], X2[j]))
                cycle_pairs.append((X1_cycle_list[i], X2_cycle_list[j]))
                if len(cycle_pairs) >=5:
                    break
    else:
        cycle_pairs = None
    
    # 고정 스타일 (색/마커/투명도)
    C_NORMAL = "#1f77b4"  # tab:blue
    C_ABNORMAL = "#d62728"  # tab:red
    M_NORMAL = "o"
    M_ABNORMAL = "^"
    S = 8
    ALPHA = 0.7

    def _scatter(ax, df, label, color, marker):
        if len(df) == 0:
            return
        ax.scatter(
            df["tsne_1"].values,
            df["tsne_2"].values,
            s=S,
            alpha=ALPHA,
            label=label,
            color=color,
            marker=marker,
            edgecolors="none",
            rasterized=True,
        )

    def _centroid(ax, df, color, label):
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
            label=f"{label} centroid",
        )
        return c

    # -------- 1) 두 패널 그림 --------
    plt.figure(figsize=(20, 10), dpi=220)
    plt.suptitle(
        "t-SNE visualization : cycle normal / abnormal", fontsize=22, fontweight="bold"
    )

    # 좌: Normal만
    ax = plt.subplot(1, 2, 1)
    _scatter(ax, normal_df, "Normal", C_NORMAL, M_NORMAL)
    if plot_center:
        _centroid(ax, normal_df, C_NORMAL, "Normal")  # ★ 중심 표시
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_title("Normal", fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE 1", fontsize=12)
    ax.set_ylabel("t-SNE 2", fontsize=12)
    ax.legend(loc="best", fontsize=11, frameon=True)

    # 우: Abnormal만
    ax = plt.subplot(1, 2, 2)
    _scatter(ax, abnormal_df, "Abnormal", C_ABNORMAL, M_ABNORMAL)
    if plot_center:
        _centroid(ax, abnormal_df, C_ABNORMAL, "Abnormal")  # ★ 중심 표시
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_title("Abnormal", fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE 1", fontsize=12)
    ax.set_ylabel("t-SNE 2", fontsize=12)
    ax.legend(loc="best", fontsize=11, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(
        os.path.join(save_dir, f"{prefix}_embedding.png"),
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.1,
    )
    plt.close("all")

    # -------- 2) 한 패널(둘 다 겹쳐서) --------
    plt.figure(figsize=(10, 8), dpi=220)
    ax = plt.gca()
    ax.set_title("t-SNE Embedding: Normal vs Abnormal", fontsize=18, weight="bold")

    _scatter(ax, normal_df, "Normal", C_NORMAL, M_NORMAL)
    _scatter(ax, abnormal_df, "Abnormal", C_ABNORMAL, M_ABNORMAL)

    if cycle_list is not None:
        
        for pos in pairs:
            ax.scatter(
                pos[0][0],
                pos[0][1],
                s=11,
                alpha=ALPHA,
                color='limegreen',
                marker=M_NORMAL,
                edgecolors="none",
                rasterized=True,
            )
            ax.scatter(
                pos[1][0],
                pos[1][1],
                s=S,
                alpha=ALPHA,
                color='orange',
                marker=M_NORMAL,
                edgecolors="none",
                rasterized=True,
            )


    # ★ 두 클래스 중심을 진하게 표시
    if plot_center:
        c0 = _centroid(ax, normal_df, C_NORMAL, "Normal")
        c1 = _centroid(ax, abnormal_df, C_ABNORMAL, "Abnormal")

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
    
    return cycle_pairs



def loss_visual(loss_dict, save_dir):
    
    matplotlib.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.6,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    })
    
    """
    draw loss curves
    """
    train_loss_dict = loss_dict["train"]
    val_loss_dict = loss_dict["val"]
    x = list(range(len(train_loss_dict)))

    df_loss = pd.DataFrame(train_loss_dict).sort_index()
    train_tot_loss = df_loss["tot_loss"].values.astype(float)

    df_loss = pd.DataFrame(val_loss_dict).sort_index()
    val_tot_loss = df_loss["tot_loss"].values.astype(float)

    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    ax.plot(x, train_tot_loss,  color="tab:red", linestyle="-",  label="NLP Pre-trained - Training Loss")
    ax.plot(x, val_tot_loss, color="tab:blue", linestyle="-", label="NLP Pre-trained - Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(-0.002,0.027)
    # 범례는 메인에 넣기 (원하면 위치 조절)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    plt.savefig(save_dir + "/" + "loss.png")
    plt.close("all")
    # ---------------------------
    # (2) 후반부 확대 (마지막 1/3 또는 최소 10 epoch)
    # ---------------------------
    win = max(10, len(x) // 3)
    xz = x[-win:]
    train_tot_z = train_tot_loss[-win:]
    val_tot_z = val_tot_loss[-win:]

    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    ax.plot(xz, train_tot_z,  color="tab:red", linestyle="-",  label="NLP Pre-trained - Training Loss")
    ax.plot(xz, val_tot_z, color="tab:blue", linestyle="-", label="NLP Pre-trained - Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")

    # 범례는 메인에 넣기 (원하면 위치 조절)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_zoom.png"))
    plt.close("all")
