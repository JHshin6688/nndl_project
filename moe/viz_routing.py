"""Routing figures: (1) expert colour map over images, (2) the 9 patches with highest router probability per expert."""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = np.array(plt.get_cmap("tab10").colors[:8])


def load(coco, f):
    return np.array(Image.open(f"{coco}/val2017/{f}").convert("RGB").resize((224, 224), Image.BICUBIC))


def make(data, route, probs, coco, out, name, n_img=8):
    # (1) routing maps
    fig, axes = plt.subplots(2, (n_img + 1) // 2, figsize=(3 * ((n_img + 1) // 2), 6))
    for ax, r in zip(axes.ravel(), range(n_img)):
        img = load(coco, data.files[r]) / 255.0
        grid = np.kron(route[r].reshape(14, 14), np.ones((16, 16), int))
        ax.imshow(0.55 * img + 0.45 * COLORS[grid])
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[e]) for e in range(8)]
    fig.legend(handles, [f"E{e}" for e in range(8)], loc="lower center", ncol=8)
    fig.savefig(f"{out}/{name}_routing_maps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # (2) top-9 patches per expert (one patch per image, by router probability of that expert)
    fig, axes = plt.subplots(8, 9, figsize=(13, 12))
    for e in range(8):
        pe = probs[:, :, e].astype(np.float32)
        best = pe.max(1)
        order = np.argsort(-best)[:9]
        for c in range(9):
            ax = axes[e, c]
            ax.axis("off")
            if c >= len(order):
                continue
            r = order[c]
            p = int(pe[r].argmax())
            row, col = divmod(p, 14)
            img = load(coco, data.files[r])
            y0, x0 = max(row * 16 - 16, 0), max(col * 16 - 16, 0)
            ax.imshow(img[y0:y0 + 48, x0:x0 + 48])
        axes[e, 0].set_title(f"E{e}", loc="left", fontsize=9)
    fig.savefig(f"{out}/{name}_top9.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
