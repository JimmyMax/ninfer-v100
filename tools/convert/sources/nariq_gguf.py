"""NariQ trellis-coded GGUF read as a standard llama.cpp GGUF of ggml blocks.

The nari-labs NariQ export keeps llama.cpp's Qwen3.5 tensor directory, its header, its
head-interleaved attention rows and its tiled GDN value heads; only the projection block type is
replaced by the trellis codes ``TRL1``..``TRL6``. The fork's CPU reference turns a coded matrix
into the primal weight in the row-major ``[N, K]`` order a standard GGUF stores, so the block
importer can read the file as if the projections were ordinary ggml blocks: this reader decodes a
coded tensor with ``libnariq-decode.so`` on demand and re-encodes the requested rows as Q6_K
blocks (the GDN controls as Q8_0, the storage ``gdn_control_source`` handles directly). The banded
output head is assembled into the row-major ``output.weight`` the importer expects.

Decoding is the fork's reference, not a reimplementation: ``ggml_trellis_dequantize`` applies the
side transforms and gathers and returns the primal weight, so no llama.cpp convention is undone
here - ``gguf_blocks`` does that, as it does for any other Qwen3.5 GGUF.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from math import prod
import os
from pathlib import Path

import numpy as np

from .gguf import GGUFFile, TensorInfo

TRELLIS_TYPES = frozenset(range(44, 50))
TRELLIS_BITS = {type_id: type_id - 43 for type_id in TRELLIS_TYPES}

GGML_Q6_K = 14
GGML_Q8_0 = 8

# The fork keeps the upstream tensor type numbers: F32, F16, I32.
_SIDE_DTYPES = {0: "<f4", 1: "<f2", 26: "<i4"}

# A coded matrix without a ``trellis.desc.<name>`` entry is stored without side transforms.
_IDENTITY_DESC = (0, 0, 1, 0, 0, 1, 0)

_C_FLOAT = ctypes.POINTER(ctypes.c_float)
_C_UINT16 = ctypes.POINTER(ctypes.c_uint16)
_C_INT32 = ctypes.POINTER(ctypes.c_int32)


def encode_q6_k(values: np.ndarray) -> np.ndarray:
    """Q6_K blocks for rows of whole 256-value super-blocks.

    ``block_q6_K`` is 128 ``ql`` bytes, 64 ``qh`` bytes, sixteen int8 scales and one binary16 ``d``;
    a value is ``d * scale[group] * (code - 32)``. The scale of each 16-value group is chosen from
    its amplitude, so the code layout - not a reimplementation of llama.cpp's search - is what this
    encoder has to match.
    """

    rows, k = values.shape
    if k % 256:
        raise ValueError(f"Q6_K needs whole 256-value super-blocks, got {k} columns")
    super_blocks = k // 256
    groups = np.ascontiguousarray(values, dtype=np.float32).reshape(
        rows, super_blocks, 16, 16
    )
    amplitude = np.abs(groups).max(axis=-1)
    wanted = np.where(amplitude > 0, amplitude / np.float32(31.0), np.float32(1.0))
    d = np.maximum(wanted.max(axis=-1) / np.float32(127.0), np.float32(1e-30))
    scales = np.clip(np.rint(wanted / d[..., None]), 1, 127).astype(np.int8)
    step = d[..., None] * scales.astype(np.float32)
    codes = np.clip(np.rint(groups / step[..., None]) + 32, 0, 63).astype(np.uint8)

    quarters = codes.reshape(rows, super_blocks, 2, 4, 32)
    low = quarters & 0x0F
    high = quarters >> 4
    ql = np.zeros((rows, super_blocks, 2, 64), dtype=np.uint8)
    ql[..., 0:32] = low[..., 0, :] | (low[..., 2, :] << 4)
    ql[..., 32:64] = low[..., 1, :] | (low[..., 3, :] << 4)
    qh = (
        high[..., 0, :]
        | (high[..., 1, :] << 2)
        | (high[..., 2, :] << 4)
        | (high[..., 3, :] << 6)
    )
    out = np.empty((rows, super_blocks, 210), dtype=np.uint8)
    out[..., 0:128] = ql.reshape(rows, super_blocks, 128)
    out[..., 128:192] = qh.reshape(rows, super_blocks, 64)
    out[..., 192:208] = scales.view(np.uint8)
    out[..., 208:210] = d.astype("<f2").view(np.uint8).reshape(rows, super_blocks, 2)
    return out.reshape(rows, super_blocks * 210)


def _encode_rows(values: np.ndarray, type_id: int) -> np.ndarray:
    if type_id == GGML_Q6_K:
        return encode_q6_k(values)
    from gguf import GGMLQuantizationType
    from gguf.quants import quantize

    return np.ascontiguousarray(
        quantize(np.ascontiguousarray(values, dtype=np.float32), GGMLQuantizationType(type_id))
    )


def _decode_library() -> ctypes.CDLL:
    candidates = []
    if os.environ.get("NARIQ_DECODE_LIB"):
        candidates.append(Path(os.environ["NARIQ_DECODE_LIB"]))
    candidates.append(Path(__file__).resolve().parents[3] / ".nariq" / "libnariq-decode.so")
    for candidate in candidates:
        if candidate.is_file():
            break
    else:
        raise ValueError(
            "the NariQ trellis decoder is missing; build .nariq/libnariq-decode.so "
            "(g++ -O3 -shared -fPIC -std=c++17 -I .nariq/ggml-include "
            ".nariq/ggml_src_ggml-trellis.cpp .nariq/nariq_shim.cpp -o "
            ".nariq/libnariq-decode.so) or set NARIQ_DECODE_LIB"
        )
    library = ctypes.CDLL(str(candidate))
    library.ggml_trellis_dequantize.restype = ctypes.c_bool
    library.ggml_trellis_dequantize.argtypes = (
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        _C_UINT16,
        _C_FLOAT,
        _C_FLOAT,
        _C_INT32,
        _C_INT32,
        _C_INT32,
        ctypes.c_int,
        _C_FLOAT,
    )
    return library


class NariQGGUF(GGUFFile):
    """A NariQ GGUF as a standard GGUF of ggml blocks (see the module docstring)."""

    def __init__(
        self,
        path: str | Path,
        *,
        block_type: int = GGML_Q6_K,
        control_type: int = GGML_Q8_0,
        cache_bytes: int = 20 << 30,
    ) -> None:
        super().__init__(path)
        originals = dict(self.tensors)
        self._originals = originals
        library = _decode_library()
        coded: dict[str, tuple] = {}
        for name, info in originals.items():
            if info.type_id not in TRELLIS_TYPES:
                continue
            base = name[: -len(".weight")] if name.endswith(".weight") else name
            desc = self.kv.get(f"trellis.desc.{base}")
            coded[name] = (
                info,
                self._side(base + ".trellis_s16"),
                self._side(base + ".trellis_pre"),
                self._side(base + ".trellis_post"),
                self._side(base + ".trellis_pin", optional=True),
                self._side(base + ".trellis_pout", optional=True),
                tuple(desc) if desc is not None else _IDENTITY_DESC,
            )
        self._library = library
        self._coded = coded
        self._values: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cached_bytes = 0
        self._cache_bytes = cache_bytes
        self._bands = sorted(
            (
                name
                for name in originals
                if name.startswith("output.band") and name.endswith(".weight")
            ),
            key=lambda name: int(name[len("output.band") : -len(".weight")]),
        )
        if not self._bands:
            raise ValueError(f"{self.path}: no banded output head")
        self._gather = self._side("output.vocab_gather")
        tensors: dict[str, TensorInfo] = {}
        for name, info in originals.items():
            if ".trellis_" in name or name == "output.vocab_gather":
                continue
            if name.startswith("output.band"):
                continue
            tensors[name] = info
        for name in coded:
            if name not in tensors:
                continue
            target = control_type if name.endswith((".ssm_alpha.weight", ".ssm_beta.weight")) else block_type
            tensors[name] = TensorInfo(name, tensors[name].shape, target, 0)
        tensors["output.weight"] = TensorInfo(
            "output.weight",
            (int(self._gather.shape[0]), coded[self._bands[0]][0].shape[1]),
            block_type,
            0,
        )
        self.tensors = tensors

    def __exit__(self, *exc) -> None:
        self._values.clear()
        self._cached_bytes = 0
        super().__exit__(*exc)

    def close(self) -> None:
        self.__exit__()

    def _side(self, name: str, optional: bool = False) -> np.ndarray | None:
        info = self._originals.get(name)
        if info is None:
            if optional:
                return None
            raise ValueError(f"{self.path}: the coded tensor is missing {name}")
        dtype = _SIDE_DTYPES.get(info.type_id)
        if dtype is None:
            raise ValueError(f"{self.path}: {name} is {info.type_name}")
        start = self.data_offset + info.offset
        size = info.elements * np.dtype(dtype).itemsize
        raw = np.asarray(self._map[start : start + size])
        return np.frombuffer(raw, dtype=dtype).copy()

    @staticmethod
    def _coded_bytes(info: TensorInfo) -> int:
        if info.type_id in TRELLIS_TYPES:
            return info.elements // 16 * 2 * TRELLIS_BITS[info.type_id]
        return info.nbytes

    def _decode(self, name: str) -> np.ndarray:
        info, s16, pre, post, pin, pout, desc = self._coded[name]
        k, n = int(info.shape[1]), int(info.shape[0])
        start = self.data_offset + info.offset
        code = np.asarray(self._map[start : start + self._coded_bytes(info)])
        scales = np.ascontiguousarray(s16).view(np.uint16)
        out = np.empty((n, k), dtype=np.float32)
        accepted = self._library.ggml_trellis_dequantize(
            info.type_id,
            int(code.ctypes.data),
            k,
            n,
            scales.ctypes.data_as(_C_UINT16),
            np.ascontiguousarray(pre, dtype=np.float32).ctypes.data_as(_C_FLOAT),
            np.ascontiguousarray(post, dtype=np.float32).ctypes.data_as(_C_FLOAT),
            None if pin is None else np.ascontiguousarray(pin, np.int32).ctypes.data_as(_C_INT32),
            None if pout is None else np.ascontiguousarray(pout, np.int32).ctypes.data_as(_C_INT32),
            (ctypes.c_int32 * len(desc))(*desc),
            len(desc),
            out.ctypes.data_as(_C_FLOAT),
        )
        if not accepted:
            raise ValueError(f"{self.path}: the trellis decoder rejected {name}")
        return out

    def _head(self) -> np.ndarray:
        gather = self._gather.astype(np.int64)
        rows = int(gather.shape[0])
        hidden = int(self._coded[self._bands[0]][0].shape[1])
        out = np.empty((rows, hidden), dtype=np.float32)
        order = np.argsort(gather)
        written = 0
        for band in self._bands:
            values = self._decode(band)
            out[order[written : written + values.shape[0]]] = values
            written += values.shape[0]
        if written != rows:
            raise ValueError(f"{self.path}: the output bands hold {written} rows, not {rows}")
        return out

    def _matrix(self, name: str) -> np.ndarray:
        cached = self._values.get(name)
        if cached is not None:
            self._values.move_to_end(name)
            return cached
        values = self._head() if name == "output.weight" else self._decode(name)
        self._values[name] = values
        self._cached_bytes += values.nbytes
        while self._cached_bytes > self._cache_bytes and len(self._values) > 1:
            _, dropped = self._values.popitem(last=False)
            self._cached_bytes -= dropped.nbytes
        return values

    def read_blocks(
        self, name: str, row_begin: int = 0, row_end: int | None = None
    ) -> np.ndarray:
        info = self.tensors.get(name)
        if info is not None and (name in self._coded or name == "output.weight"):
            rows = prod(info.shape[:-1])
            end = rows if row_end is None else row_end
            if not 0 <= row_begin <= end <= rows:
                raise ValueError(f"{name}: row range [{row_begin},{end}) is outside {rows}")
            return _encode_rows(self._matrix(name)[row_begin:end], info.type_id)
        return super().read_blocks(name, row_begin, row_end)


def open_block_gguf(path: str | Path) -> GGUFFile:
    """Open a stored-block GGUF; trellis codes decode on demand instead of failing the import."""

    probe = GGUFFile(path)
    try:
        coded = any(info.type_id in TRELLIS_TYPES for info in probe.tensors.values())
    finally:
        probe.__exit__()
    return NariQGGUF(path) if coded else GGUFFile(path)


__all__ = ["NariQGGUF", "encode_q6_k", "open_block_gguf"]
