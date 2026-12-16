"""Zero-dependency pure-NumPy IEEE FITS and astro image I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_FITS_BLOCK_BYTES = 2880
_FITS_CARD_CHARS = 80
_BITPIX_DTYPES: dict[int, str] = {
    8: ">u1",
    16: ">i2",
    32: ">i4",
    -32: ">f4",
    -64: ">f8",
}
_STRUCTURAL_KEYS = frozenset(
    {
        "SIMPLE",
        "BITPIX",
        "NAXIS",
        "NAXIS1",
        "NAXIS2",
        "NAXIS3",
        "BSCALE",
        "BZERO",
        "EXTEND",
        "END",
    }
)
_FITS_SUFFIXES = (".fits", ".fit", ".fts")
_TIFF_SUFFIXES = (".tif", ".tiff")


@dataclass
class AstroImage:
    """In-memory astronomical image container with metadata preservation."""

    data: np.ndarray
    header: dict[str, Any] = field(default_factory=dict)
    raw_cards: list[str] = field(default_factory=list)
    source_format: str = "fits"
    was_2d: bool = False


def _format_card_kv(key: str, value: Any, comment: str | None = None) -> str:
    """Format a standard 80-character FITS keyword=value card."""
    key_up = key.upper().strip()[:8]
    if isinstance(value, bool):
        val_str = f"{'T' if value else 'F':>20}"
    elif isinstance(value, int):
        val_str = f"{value:>20d}"
    elif isinstance(value, float):
        val_str = f"{value:>20.10G}"
    else:
        escaped = str(value).replace("'", "''")
        inner = f"'{escaped}'"
        if len(inner) < 20:
            inner = inner.ljust(20)
        val_str = inner

    base = f"{key_up:<8}= {val_str}"
    if comment:
        base = f"{base} / {comment}"
    return base[:_FITS_CARD_CHARS].ljust(_FITS_CARD_CHARS)


def _format_history_cards(message: str) -> list[str]:
    """Wrap a history string into one or more 80-char FITS HISTORY cards."""
    clean = message.encode("ascii", errors="replace").decode("ascii").replace("\n", " ").strip()
    if not clean:
        return []
    chunk_len = _FITS_CARD_CHARS - 8  # "HISTORY " prefix
    return [
        f"HISTORY {clean[i : i + chunk_len]}".ljust(_FITS_CARD_CHARS)
        for i in range(0, len(clean), chunk_len)
    ]


def _normalize_raw_card(card: str) -> str:
    ascii_card = card.encode("ascii", errors="replace").decode("ascii")
    return ascii_card[:_FITS_CARD_CHARS].ljust(_FITS_CARD_CHARS)


def _strip_fits_comment(raw_val: str) -> str:
    """Strip trailing ``/ comment`` outside single-quoted FITS strings."""
    in_quotes = False
    i = 0
    while i < len(raw_val):
        ch = raw_val[i]
        if ch == "'":
            if in_quotes and i + 1 < len(raw_val) and raw_val[i + 1] == "'":
                i += 2
                continue
            in_quotes = not in_quotes
        elif ch == "/" and not in_quotes:
            return raw_val[:i].strip()
        i += 1
    return raw_val.strip()


def _parse_card_value(card: str) -> tuple[str, Any]:
    """Parse a keyword and Python value from an 80-character FITS card."""
    key = card[:8].strip().upper()
    if not key:
        return "", ""
    if key in ("HISTORY", "COMMENT"):
        return key, card[8:].strip()
    if card[8:10] != "= ":
        return key, card[8:].strip()

    body = _strip_fits_comment(card[10:])
    if not body:
        return key, ""
    if body.startswith("'"):
        end_idx = 1
        chars: list[str] = []
        while end_idx < len(body):
            if body[end_idx] == "'":
                if end_idx + 1 < len(body) and body[end_idx + 1] == "'":
                    chars.append("'")
                    end_idx += 2
                    continue
                break
            chars.append(body[end_idx])
            end_idx += 1
        return key, "".join(chars).rstrip()
    if body == "T":
        return key, True
    if body == "F":
        return key, False
    try:
        return key, int(body)
    except ValueError:
        pass
    try:
        return key, float(body)
    except ValueError:
        return key, body


def read_fits(path: str | Path) -> AstroImage:
    """Read a 2D or 3D primary-HDU FITS file using pure NumPy."""
    fpath = Path(path)
    with fpath.open("rb") as fh:
        header_cards: list[str] = []
        found_end = False
        while not found_end:
            block = fh.read(_FITS_BLOCK_BYTES)
            if len(block) < _FITS_BLOCK_BYTES:
                raise ValueError(f"Truncated FITS header in {fpath}")
            text = block.decode("ascii", errors="replace")
            for idx in range(0, _FITS_BLOCK_BYTES, _FITS_CARD_CHARS):
                card = text[idx : idx + _FITS_CARD_CHARS]
                if card[:3] == "END" and card[3:].strip() == "":
                    found_end = True
                    break
                header_cards.append(card)

        header: dict[str, Any] = {}
        raw_cards: list[str] = []
        history_entries: list[str] = []
        for card in header_cards:
            key, val = _parse_card_value(card)
            if not key:
                continue
            if key == "HISTORY":
                history_entries.append(str(val))
                raw_cards.append(card)
            elif key == "COMMENT":
                raw_cards.append(card)
            else:
                header[key] = val
                if key not in _STRUCTURAL_KEYS:
                    raw_cards.append(card)

        if history_entries:
            header["HISTORY"] = history_entries

        bitpix = int(header.get("BITPIX", -32))
        if bitpix not in _BITPIX_DTYPES:
            raise ValueError(f"Unsupported FITS BITPIX={bitpix} in {fpath}")
        naxis = int(header.get("NAXIS", 0))
        if naxis not in (2, 3):
            raise ValueError(f"Expected NAXIS=2 or 3 in {fpath}, got NAXIS={naxis}")

        naxis1 = int(header["NAXIS1"])
        naxis2 = int(header["NAXIS2"])
        naxis3 = int(header.get("NAXIS3", 1)) if naxis == 3 else 1
        was_2d = naxis == 2

        count = naxis3 * naxis2 * naxis1
        dtype = np.dtype(_BITPIX_DTYPES[bitpix])
        raw_bytes = fh.read(count * dtype.itemsize)
        if len(raw_bytes) < count * dtype.itemsize:
            raise ValueError(
                f"Truncated FITS data payload in {fpath}: expected {count * dtype.itemsize} bytes, got {len(raw_bytes)}"
            )

    arr = np.frombuffer(raw_bytes, dtype=dtype, count=count)
    bscale = float(header.get("BSCALE", 1.0))
    bzero = float(header.get("BZERO", 0.0))
    if bscale != 1.0 or bzero != 0.0:
        arr = arr.astype(np.float64) * bscale + bzero
    arr_f32 = np.ascontiguousarray(arr.reshape((naxis3, naxis2, naxis1)), dtype=np.float32)

    return AstroImage(
        data=arr_f32,
        header=header,
        raw_cards=raw_cards,
        source_format="fits",
        was_2d=was_2d,
    )


def write_fits(
    path: str | Path,
    data: np.ndarray,
    *,
    raw_cards: Sequence[str] | None = None,
    history: Sequence[str] | None = None,
    was_2d: bool = False,
) -> Path:
    """Write a float32 ``(H, W)`` or ``(C, H, W)`` array as a standard primary-HDU FITS file."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        h, w = arr.shape
        c = 1
        emit_2d = True
        payload = arr
    elif arr.ndim == 3:
        c, h, w = arr.shape
        emit_2d = bool(was_2d and c == 1)
        payload = arr[0] if emit_2d else arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image for FITS, got shape {arr.shape}")

    cards: list[str] = [
        _format_card_kv("SIMPLE", True, "Standard FITS format"),
        _format_card_kv("BITPIX", -32, "IEEE single-precision floating point"),
        _format_card_kv("NAXIS", 2 if emit_2d else 3, "Number of data axes"),
        _format_card_kv("NAXIS1", int(w), "Width (pixels)"),
        _format_card_kv("NAXIS2", int(h), "Height (pixels)"),
    ]
    if not emit_2d:
        cards.append(_format_card_kv("NAXIS3", int(c), "Channels"))

    has_creator = False
    if raw_cards:
        for rc in raw_cards:
            key, _ = _parse_card_value(_normalize_raw_card(rc))
            if not key or key in _STRUCTURAL_KEYS:
                continue
            if key == "CREATOR":
                has_creator = True
            cards.append(_normalize_raw_card(rc))

    if not has_creator:
        cards.append(_format_card_kv("CREATOR", "OpenAstroAI", "Open-source astro restoration engine"))

    if history:
        for item in history:
            cards.extend(_format_history_cards(item))

    cards.append("END".ljust(_FITS_CARD_CHARS))

    header_str = "".join(cards)
    header_rem = len(header_str) % _FITS_BLOCK_BYTES
    if header_rem:
        header_str += " " * (_FITS_BLOCK_BYTES - header_rem)
    header_bytes = header_str.encode("ascii")

    data_bytes = np.ascontiguousarray(payload, dtype=">f4").tobytes()
    data_rem = len(data_bytes) % _FITS_BLOCK_BYTES
    pad_bytes = b"\x00" * ((_FITS_BLOCK_BYTES - data_rem) if data_rem else 0)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header_bytes)
        fh.write(data_bytes)
        if pad_bytes:
            fh.write(pad_bytes)
    return out_path


def load_astro_image(path: str | Path) -> AstroImage:
    """Load ``.fits`` / ``.fit`` / ``.fts``, ``.npy``, or optional ``.tiff`` into ``AstroImage``."""
    fpath = Path(path)
    suffix = fpath.suffix.lower()
    if suffix in _FITS_SUFFIXES:
        return read_fits(fpath)
    if suffix == ".npy":
        arr = np.asarray(np.load(fpath), dtype=np.float32)
        if arr.ndim == 2:
            return AstroImage(data=arr[None, ...], header={}, raw_cards=[], source_format="npy", was_2d=True)
        if arr.ndim == 3:
            return AstroImage(data=arr, header={}, raw_cards=[], source_format="npy", was_2d=False)
        raise ValueError(f"Expected 2D or 3D array in {fpath}, got shape {arr.shape}")
    if suffix in _TIFF_SUFFIXES:
        try:
            import tifffile
        except ImportError as exc:
            raise ImportError(
                "Reading TIFF images requires 'tifffile' (install with: pip install 'openastroai[io]')."
            ) from exc
        arr = np.asarray(tifffile.imread(fpath), dtype=np.float32)
        if arr.ndim == 2:
            return AstroImage(data=arr[None, ...], header={}, raw_cards=[], source_format="tiff", was_2d=True)
        if arr.ndim == 3:
            # Convert HWC to CHW if channel dimension is last and small
            if arr.shape[2] <= 4 and arr.shape[0] > 4 and arr.shape[1] > 4:
                arr = np.transpose(arr, (2, 0, 1))
            return AstroImage(
                data=np.ascontiguousarray(arr, dtype=np.float32),
                header={},
                raw_cards=[],
                source_format="tiff",
                was_2d=False,
            )
        raise ValueError(f"Expected 2D or 3D TIFF in {fpath}, got shape {arr.shape}")
    raise ValueError(f"Unsupported image extension {suffix!r} for {fpath}; supported: .fits/.fit/.fts, .npy, .tif/.tiff")


def save_astro_image(
    path: str | Path,
    image: AstroImage | np.ndarray,
    *,
    history: Sequence[str] | None = None,
) -> Path:
    """Save ``AstroImage`` or NumPy array to ``.fits``, ``.npy``, or optional ``.tiff``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    if isinstance(image, AstroImage):
        arr = np.asarray(image.data, dtype=np.float32)
        raw_cards = image.raw_cards
        was_2d = image.was_2d
    else:
        raw = np.asarray(image, dtype=np.float32)
        was_2d = raw.ndim == 2
        arr = raw[None, ...] if was_2d else raw
        raw_cards = None

    if suffix in _FITS_SUFFIXES:
        return write_fits(out_path, arr, raw_cards=raw_cards, history=history, was_2d=was_2d)
    if suffix == ".npy":
        to_save = arr[0] if (was_2d and arr.shape[0] == 1) else arr
        np.save(out_path, np.ascontiguousarray(to_save, dtype=np.float32))
        return out_path
    if suffix in _TIFF_SUFFIXES:
        try:
            import tifffile
        except ImportError as exc:
            raise ImportError(
                "Writing TIFF images requires 'tifffile' (install with: pip install 'openastroai[io]')."
            ) from exc
        if was_2d and arr.shape[0] == 1:
            to_save = arr[0]
        elif arr.shape[0] in (3, 4):
            to_save = np.transpose(arr, (1, 2, 0))
        else:
            to_save = arr
        tifffile.imwrite(out_path, np.ascontiguousarray(to_save, dtype=np.float32))
        return out_path
    raise ValueError(f"Unsupported output extension {suffix!r} for {out_path}; supported: .fits/.fit/.fts, .npy, .tif/.tiff")
