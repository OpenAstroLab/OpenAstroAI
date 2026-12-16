"""Seamless Hann-window overlap-tile inference for large-megapixel images."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def _make_blend_window(tile_size: int, overlap: int, guard_margin: int = 0) -> np.ndarray:
    """Create a 2D raised-cosine taper window summing smoothly across overlapping tiles."""
    if guard_margin > 0:
        if 2 * guard_margin >= overlap:
            raise ValueError(f"2 * guard_margin ({2 * guard_margin}) must be < overlap ({overlap})")
        eff = overlap - 2 * guard_margin
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, eff + 1, dtype=np.float32) / (eff + 1)))
        win1d = np.ones(tile_size, dtype=np.float32)
        win1d[:guard_margin] = 0.0
        win1d[-guard_margin:] = 0.0
        win1d[guard_margin : overlap - guard_margin] = ramp
        win1d[tile_size - overlap + guard_margin : tile_size - guard_margin] = ramp[::-1]
        return np.outer(win1d, win1d).astype(np.float32)
    if overlap <= 0:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1)))
    win1d = np.ones(tile_size, dtype=np.float32)
    win1d[:overlap] = ramp
    win1d[-overlap:] = ramp[::-1]
    return np.outer(win1d, win1d).astype(np.float32)


class TiledDenoiser:
    """Run any fixed-size ``(1, C, T, T)`` tile denoiser seamlessly over arbitrary ``(1, C, H, W)`` arrays."""

    def __init__(
        self,
        tile_fn: Callable[[np.ndarray], np.ndarray],
        *,
        tile_size: int = 512,
        overlap: int = 32,
        guard_margin: int = 0,
        out_channels: int | None = None,
    ) -> None:
        if overlap < 0 or overlap >= tile_size // 2:
            raise ValueError(f"overlap ({overlap}) must be in [0, tile_size // 2)")
        if guard_margin < 0 or (guard_margin > 0 and 2 * guard_margin >= overlap):
            raise ValueError(f"guard_margin ({guard_margin}) must satisfy 0 <= 2 * guard_margin < overlap ({overlap})")
        self.tile_fn = tile_fn
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.guard_margin = int(guard_margin)
        self.out_channels = None if out_channels is None else int(out_channels)
        self._window = _make_blend_window(self.tile_size, self.overlap, self.guard_margin)[None, None, :, :]

    def _tile_starts(self, length: int) -> list[int]:
        ts = self.tile_size
        stride = ts - self.overlap
        if length <= ts:
            return [0]
        starts = list(range(0, length - ts, stride))
        if not starts or starts[-1] != length - ts:
            starts.append(length - ts)
        return starts

    def run(self, image: np.ndarray) -> np.ndarray:
        """Process a ``(1, C, H, W)`` or ``(C, H, W)`` float32 NumPy array via overlap blending."""
        squeeze_batch = image.ndim == 3
        arr = image[None, ...] if squeeze_batch else image
        if arr.ndim != 4 or arr.shape[0] != 1:
            raise ValueError(f"Expected (C, H, W) or (1, C, H, W), got shape {arr.shape}")

        _, c, h, w = arr.shape
        if h == 0 or w == 0:
            raise ValueError(f"Expected non-empty spatial dimensions, got {(h, w)}")
        ts = self.tile_size
        guard = self.guard_margin
        pad_h = max(0, ts - (h + 2 * guard))
        pad_w = max(0, ts - (w + 2 * guard))
        if guard > 0 or pad_h > 0 or pad_w > 0:
            pad_mode = "edge" if (h < 2 or w < 2) else "reflect"
            work = np.pad(arr, ((0, 0), (0, 0), (guard, guard + pad_h), (guard, guard + pad_w)), mode=pad_mode)
        else:
            work = arr
        _, _, wh, ww = work.shape

        out_c = c if self.out_channels is None else self.out_channels
        acc = np.zeros((1, out_c, wh, ww), dtype=np.float32)
        wsum = np.zeros((1, 1, wh, ww), dtype=np.float32)

        ys = self._tile_starts(wh)
        xs = self._tile_starts(ww)
        win = self._window

        for y0 in ys:
            for x0 in xs:
                tile = np.ascontiguousarray(work[:, :, y0 : y0 + ts, x0 : x0 + ts], dtype=np.float32)
                out_tile = np.asarray(self.tile_fn(tile), dtype=np.float32)
                acc[:, :, y0 : y0 + ts, x0 : x0 + ts] += out_tile * win
                wsum[:, :, y0 : y0 + ts, x0 : x0 + ts] += win

        out = acc / np.maximum(wsum, 1e-8)
        out = out[:, :, guard : guard + h, guard : guard + w]
        return out[0] if squeeze_batch else out


class TiledStarSeparator(TiledDenoiser):
    """Seamless Hann-window overlap-tile star separator with exact ``stars = input - starless``."""

    def __init__(
        self,
        starless_tile_fn: Callable[[np.ndarray], np.ndarray],
        *,
        tile_size: int = 512,
        overlap: int = 96,
        batch_size: int = 1,
    ) -> None:
        super().__init__(starless_tile_fn, tile_size=tile_size, overlap=overlap)
        self.batch_size = max(1, int(batch_size))

    def run_separate(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Separate ``(1, C, H, W)`` or ``(C, H, W)`` array into reversible ``starless`` and ``stars``."""
        squeeze_batch = image.ndim == 3
        arr = image[None, ...] if squeeze_batch else image
        if arr.ndim != 4 or arr.shape[0] != 1:
            raise ValueError(f"Expected (C, H, W) or (1, C, H, W), got shape {arr.shape}")

        _, c, h, w = arr.shape
        if h == 0 or w == 0:
            raise ValueError(f"Expected non-empty spatial dimensions, got {(h, w)}")
        ts = self.tile_size
        pad_h = max(0, ts - h)
        pad_w = max(0, ts - w)
        if pad_h > 0 or pad_w > 0:
            pad_mode = "edge" if (h < 2 or w < 2) else "reflect"
            work = np.pad(arr, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode=pad_mode)
        else:
            work = arr
        _, _, wh, ww = work.shape

        out_c = c if self.out_channels is None else self.out_channels
        acc = np.zeros((1, out_c, wh, ww), dtype=np.float32)
        wsum = np.zeros((1, 1, wh, ww), dtype=np.float32)
        ys = self._tile_starts(wh)
        xs = self._tile_starts(ww)
        win = self._window

        coords = [(y0, x0) for y0 in ys for x0 in xs]
        bs = self.batch_size
        for start in range(0, len(coords), bs):
            chunk = coords[start : start + bs]
            batch_tiles = np.concatenate(
                [np.ascontiguousarray(work[:, :, y0 : y0 + ts, x0 : x0 + ts], dtype=np.float32) for y0, x0 in chunk],
                axis=0,
            )
            out_batch = np.asarray(self.tile_fn(batch_tiles), dtype=np.float32)
            for idx, (y0, x0) in enumerate(chunk):
                acc[:, :, y0 : y0 + ts, x0 : x0 + ts] += out_batch[idx : idx + 1] * win
                wsum[:, :, y0 : y0 + ts, x0 : x0 + ts] += win

        starless = (acc / np.maximum(wsum, 1e-8))[:, :, :h, :w]
        stars = arr.astype(np.float32, copy=False) - starless
        if squeeze_batch:
            return {"starless": starless[0], "stars": stars[0]}
        return {"starless": starless, "stars": stars}
