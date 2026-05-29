"""
SkipFrameVLM: 跨 Chunk 的 VLM KV Cache 复用

原理：
  Chunk 之间（50步/625ms）图像变化通常很小。
  如果 MSE(new_img, prev_img) < threshold，跳过 VLM 重算，复用上一轮的 KV cache。
  Expert 的 denoising 仍然正常执行（它通过 cross-attention 读 KV cache 来生成动作）。
"""

from typing import Optional

import torch


class SkipFrameVLM:
    """
    Args:
        mse_threshold: 归一化图像 MSE 阈值，低于此值则跳过 VLM
        max_skip: 最大连续跳过次数（强制刷新防止漂移）
        warmup_chunks: 前 N 个 chunk 强制不跳过（建立 baseline KV cache）
    """

    def __init__(
        self,
        mse_threshold: float = 0.005,
        max_skip: int = 3,
        warmup_chunks: int = 1,
    ):
        self.mse_threshold = mse_threshold
        self.max_skip = max_skip
        self.warmup_chunks = warmup_chunks

        self.prev_images: Optional[list] = None
        self.prev_kv_cache: Optional[dict] = None
        self.skip_count: int = 0
        self.chunk_count: int = 0

    def should_skip(self, images: list) -> bool:
        """
        判断是否跳过本轮 VLM 前向。

        Args:
            images: list of (B, 3, H, W) 原始图像 tensors
        Returns:
            True 如果可以跳过
        """
        self.chunk_count += 1

        if self.chunk_count <= self.warmup_chunks:
            return False

        if self.prev_images is None:
            return False

        if self.skip_count >= self.max_skip:
            return False

        for prev_img, new_img in zip(self.prev_images, images):
            mse = torch.nn.functional.mse_loss(
                prev_img.float(), new_img.float()
            ).item()
            if mse > self.mse_threshold:
                return False

        return True

    def record(self, images: list, kv_cache: dict) -> None:
        """记录本轮 VLM 前向的图像和 KV cache。"""
        self.prev_images = [img.detach().clone() for img in images]
        self.prev_kv_cache = kv_cache
        self.skip_count = 0

    def record_skip(self) -> None:
        """记录一次跳过。"""
        self.skip_count += 1

    def get_cached_kv(self) -> Optional[dict]:
        """获取缓存的 KV cache。"""
        return self.prev_kv_cache

    def reset(self) -> None:
        """重置状态（新 episode 开始时调用）。"""
        self.prev_images = None
        self.prev_kv_cache = None
        self.skip_count = 0
        self.chunk_count = 0
