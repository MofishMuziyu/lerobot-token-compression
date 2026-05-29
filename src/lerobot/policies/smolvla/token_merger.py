"""
TokenMerger: 训练无关的视觉 Token 压缩模块

三种保护信号（任一命中则保留）：
  1. 几何边界：Canny 边缘检测 → token 对应区域边缘密度 > threshold
  2. 颜色差异度：token 区域内 RGB 方差 > threshold  
  3. 语义重要性：Expert cross-attention 权重（后续 chunk 可用）

未保护的 token 通过 Bipartite Matching 两两合并（类似 ToMe）。
"""

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class TokenMerger:
    """
    Args:
        keep_ratio: 保留下限比例 [0.0, 1.0]，确保至少 keep_ratio 的 token 不被合并
        edge_threshold: Canny 边缘密度阈值 (0~1)，超过此值的 token 强制保留
        color_threshold: RGB 方差阈值 (归一化后)，超过此值的 token 强制保留
        attn_threshold: 交叉注意力权重阈值，超过此值的 token 强制保留
    """

    def __init__(
        self,
        keep_ratio: float = 0.3,
        edge_threshold: float = 0.03,
        color_threshold: float = 0.05,
        attn_threshold: float = 0.5,
        canny_low: int = 50,
        canny_high: int = 150,
    ):
        self.keep_ratio = keep_ratio
        self.edge_threshold = edge_threshold
        self.color_threshold = color_threshold
        self.attn_threshold = attn_threshold
        self.canny_low = canny_low
        self.canny_high = canny_high

    @staticmethod
    def _image_to_numpy(img: torch.Tensor) -> np.ndarray:
        """(B, 3, H, W) float [-1,1] → numpy uint8 HWC for OpenCV."""
        img_np = img.detach().cpu().float().numpy()
        img_np = (img_np + 1.0) * 127.5
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        return img_np

    @staticmethod
    def _canny_heatmap(gray: np.ndarray, low: int, high: int) -> np.ndarray:
        """单张灰度图 → Canny 边缘 heatmap (H, W) float [0,1]."""
        edges = cv2.Canny(gray, low, high).astype(np.float32) / 255.0
        return edges

    def compute_edge_scores(
        self, img: torch.Tensor, num_tokens_h: int, num_tokens_w: int
    ) -> torch.Tensor:
        """
        Args:
            img: (B, 3, H_img, W_img)
            num_tokens_h, num_tokens_w: token 网格的行列数
        Returns:
            scores: (B, num_tokens_h * num_tokens_w) 每个 token 的边缘密度
        """
        img_np = self._image_to_numpy(img)  # (B, H, W, 3)
        B, H, W = img_np.shape[0], img_np.shape[1], img_np.shape[2]

        patch_h = H / num_tokens_h
        patch_w = W / num_tokens_w
        scores = torch.zeros(B, num_tokens_h * num_tokens_w, device=img.device)

        for b in range(B):
            gray = cv2.cvtColor(img_np[b], cv2.COLOR_RGB2GRAY)
            edge_map = self._canny_heatmap(gray, self.canny_low, self.canny_high)

            for i in range(num_tokens_h):
                for j in range(num_tokens_w):
                    y0, y1 = int(i * patch_h), int((i + 1) * patch_h)
                    x0, x1 = int(j * patch_w), int((j + 1) * patch_w)
                    token_idx = i * num_tokens_w + j
                    scores[b, token_idx] = edge_map[y0:y1, x0:x1].mean()

        return scores

    def compute_color_scores(
        self, img: torch.Tensor, num_tokens_h: int, num_tokens_w: int
    ) -> torch.Tensor:
        """
        Args:
            img: (B, 3, H_img, W_img)
        Returns:
            scores: (B, num_tokens_h * num_tokens_w) RGB 最大通道差的 patch 均值
        """
        B = img.shape[0]
        normalized = (img + 1.0) / 2.0  # [-1,1] → [0,1]
        diff = normalized.max(dim=1).values - normalized.min(dim=1).values  # (B, H, W)

        patch_h = img.shape[2] / num_tokens_h
        patch_w = img.shape[3] / num_tokens_w
        scores = torch.zeros(B, num_tokens_h * num_tokens_w, device=img.device)

        for i in range(num_tokens_h):
            for j in range(num_tokens_w):
                y0, y1 = int(i * patch_h), int((i + 1) * patch_h)
                x0, x1 = int(j * patch_w), int((j + 1) * patch_w)
                token_idx = i * num_tokens_w + j
                scores[:, token_idx] = diff[:, y0:y1, x0:x1].mean(dim=(1, 2))

        return scores

    def compute_importance_mask(
        self,
        edge_scores: torch.Tensor,
        color_scores: torch.Tensor,
        attn_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        三信号融合：任一超过阈值 → 保留。
        
        Args:
            edge_scores: (B, N) 边缘密度
            color_scores: (B, N) 颜色差异度
            attn_weights: (B, N) 或 None，交叉注意力权重
        Returns:
            keep_mask: (B, N) bool
        """
        B, N = edge_scores.shape
        device = edge_scores.device

        keep = torch.zeros(B, N, dtype=torch.bool, device=device)
        keep = keep | (edge_scores > self.edge_threshold)
        keep = keep | (color_scores > self.color_threshold)

        if attn_weights is not None:
            attn_norm = attn_weights / (attn_weights.max(dim=1, keepdim=True).values + 1e-8)
            keep = keep | (attn_norm > self.attn_threshold)

        # ensure minimum keep_ratio
        num_keep = keep.sum(dim=1)
        min_keep = max(1, int(N * self.keep_ratio))
        for b in range(B):
            if num_keep[b] < min_keep:
                unprotected = (~keep[b]).nonzero(as_tuple=True)[0]
                scores_b = edge_scores[b][unprotected] + color_scores[b][unprotected]
                _, top_indices = scores_b.topk(min_keep - num_keep[b].item())
                keep[b, unprotected[top_indices]] = True

        return keep

    @staticmethod
    def bipartite_merge(img_emb: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
        """
        对未保护 token 做 bipartite matching 两两合并。

        Args:
            img_emb: (B, N, d)
            keep_mask: (B, N) bool
        Returns:
            merged: (B, K, d)  K = len(kept) + floor(len(unprotected)/2)
        """
        B, N, d = img_emb.shape
        device = img_emb.device

        all_kept = []
        for b in range(B):
            kept_tokens = img_emb[b, keep_mask[b]]  # (n_keep, d)
            unprotected = img_emb[b, ~keep_mask[b]]  # (n_unprot, d)

            if unprotected.shape[0] <= 1:
                merged = torch.cat([kept_tokens, unprotected], dim=0)
            else:
                n_u = unprotected.shape[0]
                half = n_u // 2
                sim = F.cosine_similarity(
                    unprotected[:half, None, :],
                    unprotected[half: 2 * half, None, :].transpose(0, 1),
                    dim=2,
                )  # (half, half)

                dst = sim.argmax(dim=1)  # (half,)
                merged_unprotected = (unprotected[:half] + unprotected[half: 2 * half][dst]) / 2.0

                tail = unprotected[2 * half:] if 2 * half < n_u else unprotected[0:0]

                merged = torch.cat([kept_tokens, merged_unprotected, tail], dim=0)

            all_kept.append(merged)

        return torch.stack(all_kept, dim=0)

    def __call__(
        self,
        img: torch.Tensor,
        img_emb: torch.Tensor,
        img_mask: torch.Tensor,
        attn_weights: Optional[torch.Tensor] = None,
    ):
        """
        主入口：对单张图的 embedding 做保护性合并。

        Args:
            img: (B, 3, H, W) 原始图像 [-1,1]
            img_emb: (B, N, d) SigLIP 输出的 token embeddings
            img_mask: (B,) 该图像的有效性 mask
            attn_weights: (B, N) 或 None
        Returns:
            merged_emb: (B, K, d) 合并后的 embeddings
            merged_mask: (B, K) 合并后的 per-token mask
        """
        N = img_emb.shape[1]
        # 反推 token 网格（假设正方形）
        side = int(N**0.5)
        if side * side != N:
            # 非正方形网格，不做空间感知合并，退化为纯语义合并
            if attn_weights is not None:
                keep_mask = attn_weights > (attn_weights.mean(dim=1, keepdim=True) * 1.5)
            else:
                keep_mask = torch.ones(img_emb.shape[0], N, dtype=torch.bool, device=img_emb.device)
        else:
            edge = self.compute_edge_scores(img, side, side)
            color = self.compute_color_scores(img, side, side)
            keep_mask = self.compute_importance_mask(edge, color, attn_weights)

        merged_emb = self.bipartite_merge(img_emb, keep_mask)
        K = merged_emb.shape[1]

        merged_mask = img_mask[:, None].expand(-1, K).clone()

        return merged_emb, merged_mask
