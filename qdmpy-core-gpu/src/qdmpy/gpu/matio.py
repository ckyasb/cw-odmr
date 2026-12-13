"""GPU-resident reader for QDMlab MATLAB v7.3 (HDF5) run files.

The ``imgStack*`` datasets are stored as gzip-filtered HDF5 chunks. Instead of letting
h5py inflate them on one CPU thread, the raw chunk bytes are copied to the GPU and
inflated there by nvCOMP's batched Deflate decoder. Each decompressed chunk is written
straight to its final place in the array that :class:`qdmpy.odmr.io.MatlabLoader`
returns, i.e. ``(n_pol, n_frange, y, x, n_freq)`` with the y axis flipped, so no host
copy, transpose or flip of the 3.8 GB image stack is ever made.
"""

from __future__ import annotations

import ctypes
import functools
import mmap
import os
import queue
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from loguru import logger

from qdmpy.exceptions import DataLoadError

_ZLIB_HEADER_BYTES = 2
_ZLIB_TRAILER_BYTES = 4  # adler32
_DEFLATE_FILTER_SKIPPED = 1  # bit 0 of an HDF5 chunk filter mask
_DUAL_STACKS = ("imgStack1", "imgStack2")
_READ_THREADS = 16
_BATCH_CHUNKS = 7200  # nvCOMP keeps ~10 GB/s down to a few thousand chunks per batch
_FIRST_BATCH_CHUNKS = 1800
_HOST_BUFFERS = 3
_HOST_REGISTER_PORTABLE = 1  # cudaHostRegisterPortable
_IOV_MAX = os.sysconf("SC_IOV_MAX")


class _DecompressOpts(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int),
        ("sort_before_hw_decompress", ctypes.c_int),
        ("reserved", ctypes.c_char * 56),
    ]


class _Alignments(ctypes.Structure):
    _fields_ = [
        ("input", ctypes.c_size_t),
        ("output", ctypes.c_size_t),
        ("temp", ctypes.c_size_t),
    ]


@functools.cache
def _nvcomp() -> ctypes.CDLL:
    """Load libnvcomp from the ``nvidia-libnvcomp-cu13`` wheel and declare the calls used."""
    from nvidia import libnvcomp

    torch.cuda.init()  # the CUDA runtime must be loaded before libnvcomp resolves it
    lib = ctypes.CDLL(str(Path(libnvcomp.__file__).parent / "lib64" / "libnvcomp.so.6"))
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    lib.nvcompBatchedDeflateDecompressGetRequiredAlignments.argtypes = [
        _DecompressOpts,
        ctypes.POINTER(_Alignments),
    ]
    lib.nvcompBatchedDeflateDecompressGetTempSize.argtypes = [
        sz,
        sz,
        _DecompressOpts,
        ctypes.POINTER(sz),
        sz,
        vp,
    ]
    lib.nvcompBatchedDeflateDecompressAsync.argtypes = [
        vp,
        vp,
        vp,
        vp,
        sz,
        vp,
        sz,
        vp,
        _DecompressOpts,
        vp,
        vp,
    ]
    for name in (
        "nvcompBatchedDeflateDecompressGetRequiredAlignments",
        "nvcompBatchedDeflateDecompressGetTempSize",
        "nvcompBatchedDeflateDecompressAsync",
    ):
        getattr(lib, name).restype = ctypes.c_int
    return lib


def nvcomp_available() -> bool:
    """Return True when the nvCOMP Deflate decoder and a CUDA device can be used."""
    if not torch.cuda.is_available():
        return False
    try:
        _nvcomp()
    except (ImportError, OSError):
        return False
    return True


def _check(status: int, what: str) -> None:
    if status != 0:
        msg = f"nvCOMP {what} failed with status {status}"
        raise DataLoadError(msg)


@dataclass(frozen=True)
class _ChunkTable:
    """Where each HDF5 chunk of one dataset lives in the file, and where it goes."""

    file_offsets: np.ndarray  # int64, byte offset of the stored chunk
    stored_bytes: np.ndarray  # int64
    first_row: np.ndarray  # int64, first dataset row (pixel) covered by the chunk
    filter_mask: np.ndarray  # uint32
    chunk_rows: int
    n_cols: int  # frequencies per pixel


def _chunk_table(dset: h5py.Dataset) -> _ChunkTable:
    if dset.chunks is None or dset.compression not in (None, "gzip") or dset.shuffle:
        layout = f"chunks={dset.chunks}, compression={dset.compression}, shuffle={dset.shuffle}"
        msg = f"{dset.name}: unsupported HDF5 layout for GPU decoding ({layout})"
        raise DataLoadError(msg)
    if dset.chunks[1] != dset.shape[1] or dset.dtype != np.float64:
        msg = f"{dset.name}: chunks must span whole rows of float64 ({dset.chunks}, {dset.dtype})"
        raise DataLoadError(msg)
    rows: list[tuple[int, int, int, int]] = []
    dset.id.chunk_iter(
        lambda info: rows.append(
            (info.byte_offset, info.size, info.chunk_offset[0], info.filter_mask)
        )
    )
    table = np.array(rows, dtype=np.int64)
    return _ChunkTable(
        file_offsets=table[:, 0],
        stored_bytes=table[:, 1],
        first_row=table[:, 2],
        filter_mask=table[:, 3].astype(np.uint32),
        chunk_rows=dset.chunks[0],
        n_cols=dset.shape[1],
    )


def _aligned_slots(sizes: np.ndarray, align: int) -> tuple[np.ndarray, int]:
    """Host-buffer position of each stored chunk so that its Deflate payload is aligned.

    The payload starts after the 2-byte zlib header, so each chunk is placed at
    ``k * align - 2``; returns (positions, buffer size).
    """
    slot = -(-(sizes + _ZLIB_HEADER_BYTES) // align) * align
    starts = np.concatenate([[0], np.cumsum(slot)[:-1]])
    return starts + (align - _ZLIB_HEADER_BYTES) % align, int(slot.sum()) + align


def _destination_bytes(table: _ChunkTable, slab: int, rows: int, cols: int) -> np.ndarray:
    """Byte offset in the output of each chunk, with the image y axis flipped.

    Dataset row ``p`` is pixel ``p`` of the row-major ``rows x cols`` image. Every chunk
    must stay within one image row so that it remains contiguous after the flip.
    """
    first = table.first_row
    y, x = first // cols, first % cols
    if (rows * cols) % table.chunk_rows or np.any(x + table.chunk_rows > cols):
        msg = "HDF5 chunks straddle image rows; cannot place them after the y flip"
        raise DataLoadError(msg)
    flipped_pixel = (rows - 1 - y) * cols + x
    return slab + flipped_pixel * table.n_cols * 8


@dataclass(frozen=True)
class _Part:
    """Chunks of one dataset that are read, copied to the GPU and inflated as one batch."""

    path: str
    file_offsets: np.ndarray  # ascending
    stored_bytes: np.ndarray
    compressed: np.ndarray  # bool
    dst_byte: np.ndarray
    chunk_bytes: int


@dataclass(frozen=True)
class _HostPart:
    part: _Part
    host: np.ndarray  # a view of a ring buffer
    positions: np.ndarray  # chunk start in ``host``; Deflate payloads are aligned


def _dataset_parts(
    path: str, table: _ChunkTable, dst_byte: np.ndarray, *, first: bool
) -> list[_Part]:
    """Split a dataset's chunks, in file order, into batches of at most _BATCH_CHUNKS.

    The very first batch is smaller so that decoding starts sooner.
    """
    order = np.argsort(table.file_offsets, kind="stable")
    compressed = (table.filter_mask & _DEFLATE_FILTER_SKIPPED) == 0
    chunk_bytes = table.chunk_rows * table.n_cols * 8
    head = [_FIRST_BATCH_CHUNKS] if first and len(order) > _FIRST_BATCH_CHUNKS else []
    bounds = [0, *head, *range(head[0] if head else 0, len(order), _BATCH_CHUNKS)[1:]]
    return [
        _Part(
            path,
            table.file_offsets[sel],
            table.stored_bytes[sel],
            compressed[sel],
            dst_byte[sel],
            chunk_bytes,
        )
        for sel in np.split(order, bounds[1:])
    ]


def _contiguous_runs(part: _Part, positions: np.ndarray) -> list[tuple[int, list[tuple[int, int]]]]:
    """(file offset, [(host position, bytes), ...]) per run of chunks adjacent in the file.

    One ``preadv`` call reads a run and scatters its chunks into their aligned host slots.
    """
    offsets, sizes = part.file_offsets, part.stored_bytes
    breaks = np.flatnonzero(offsets[1:] != offsets[:-1] + sizes[:-1]) + 1
    bounds = np.unique(np.concatenate([[0], breaks, np.arange(0, len(offsets), _IOV_MAX)]))
    ends = np.append(bounds[1:], len(offsets))
    return [
        (int(offsets[a]), list(zip(positions[a:b].tolist(), sizes[a:b].tolist(), strict=True)))
        for a, b in zip(bounds, ends, strict=True)
    ]


class _HostRing:
    """A few reusable, page-locked host buffers for the compressed batches.

    All buffers are faulted in together, in parallel, before the first copy (page faults
    that overlap the CUDA driver's own memory mapping stall both for tens of ms), then
    registered with CUDA: pinning memory that is already resident is cheap (~10 ms per
    400 MB), and copies from it run at full PCIe speed and asynchronously. A buffer goes
    back into the ring with the event of its copy and is reused only after that event.
    If registration fails the buffers stay pageable, which is slower but equally correct.
    """

    def __init__(self: _HostRing, n_buffers: int) -> None:
        self.n_buffers = n_buffers
        self.free: queue.Queue[tuple[np.ndarray, torch.cuda.Event | None]] = queue.Queue()
        self.registered: list[np.ndarray] = []
        self.ready = False

    def prefault(self: _HostRing, n_bytes: int, pool: ThreadPoolExecutor) -> None:
        buffers = [np.empty(n_bytes, dtype=np.uint8) for _ in range(self.n_buffers)]
        page = mmap.PAGESIZE
        step = -(-n_bytes // _READ_THREADS // page) * page

        def touch(buffer_and_start: tuple[np.ndarray, int]) -> None:
            buffer, start = buffer_and_start
            buffer[start : start + step : page] = 0

        jobs = [(b, start) for b in buffers for start in range(0, n_bytes, step)]
        list(pool.map(touch, jobs))
        cudart = torch.cuda.cudart()
        for buffer in buffers:
            status = cudart.cudaHostRegister(buffer.ctypes.data, n_bytes, _HOST_REGISTER_PORTABLE)
            if status == cudart.cudaError.success:
                self.registered.append(buffer)
            self.free.put((buffer, None))
        self.ready = True

    def take(self: _HostRing, n_bytes: int) -> np.ndarray:
        buffer, copied = self.free.get()
        if copied is not None:
            copied.synchronize()
        return buffer if buffer.nbytes >= n_bytes else np.empty(n_bytes, dtype=np.uint8)

    def give(self: _HostRing, view: np.ndarray, copied: torch.cuda.Event | None) -> None:
        buffer = view.base if isinstance(view.base, np.ndarray) else view
        self.free.put((buffer, copied))

    def release(self: _HostRing) -> None:
        """Unregister the buffers; every copy from them must have finished."""
        cudart = torch.cuda.cudart()
        for buffer in self.registered:
            cudart.cudaHostUnregister(buffer.ctypes.data)
        self.registered.clear()


def _ring_buffer_bytes(part: _Part, align: int) -> int:
    """Host bytes for a full batch, judged from this part's chunks (2 % headroom).

    A later batch that does not fit gets a buffer of its own.
    """
    per_chunk = int(part.stored_bytes.max() * 1.02) + _ZLIB_HEADER_BYTES + align
    return _BATCH_CHUNKS * per_chunk + align


def _read_part(part: _Part, align: int, pool: ThreadPoolExecutor, ring: _HostRing) -> _HostPart:
    positions, n_bytes = _aligned_slots(part.stored_bytes, align)
    host = ring.take(n_bytes)[:n_bytes]
    view = memoryview(host)
    runs = _contiguous_runs(part, positions)
    fd = os.open(part.path, os.O_RDONLY)
    try:

        def read_runs(sel: list[tuple[int, list[tuple[int, int]]]]) -> None:
            for offset, slots in sel:
                want = sum(n for _, n in slots)
                got = os.preadv(fd, [view[p : p + n] for p, n in slots], offset)
                if got != want:
                    msg = f"short read in {part.path} at {offset}: {got} of {want} bytes"
                    raise DataLoadError(msg)

        step = -(-len(runs) // _READ_THREADS)
        list(pool.map(read_runs, [runs[i : i + step] for i in range(0, len(runs), step)]))
    finally:
        os.close(fd)
    return _HostPart(part, host, positions)


@dataclass(frozen=True)
class _StackLayout:
    """Shape of the output and where each (file, dataset) slab goes."""

    paths: list[str]
    rows: int
    cols: int
    n_freqs: int
    freq: np.ndarray

    def slab_bytes(self: _StackLayout) -> int:
        return self.rows * self.cols * self.n_freqs * 8


def _checked(f: h5py.File, key: str, layout: _StackLayout) -> h5py.Dataset:
    dset = f[key]
    expected = (layout.rows * layout.cols, layout.n_freqs)
    if dset.shape != expected:
        msg = f"{f.filename}:{key} has shape {dset.shape}, expected {expected}"
        raise DataLoadError(msg)
    return dset


def _all_parts(layout: _StackLayout) -> Iterator[_Part]:
    """Every batch of every dataset in output order; chunk tables are built lazily."""
    for ipol, path in enumerate(layout.paths):
        with h5py.File(path, "r") as f:
            for irange, key in enumerate(_DUAL_STACKS):
                table = _chunk_table(_checked(f, key, layout))
                slab = (ipol * len(_DUAL_STACKS) + irange) * layout.slab_bytes()
                dst = _destination_bytes(table, slab, layout.rows, layout.cols)
                yield from _dataset_parts(path, table, dst, first=ipol == irange == 0)


def _local_cpus(device: torch.device) -> set[int]:
    """CPUs on the GPU's NUMA node that this process may use (empty if unknown)."""
    if not hasattr(os, "sched_setaffinity"):
        return set()
    props = torch.cuda.get_device_properties(device)
    bus = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    try:
        text = Path(f"/sys/bus/pci/devices/{bus}/local_cpulist").read_text().strip()
    except OSError:
        return set()
    cpus: set[int] = set()
    for item in filter(None, text.split(",")):
        low, _, high = item.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus & os.sched_getaffinity(0)


def _pin_to(cpus: set[int]) -> None:
    """Keep the calling worker thread near the GPU (host buffers then live on its node)."""
    if cpus:
        os.sched_setaffinity(0, cpus)


def _forward(
    source: Callable[[], Iterator[object]], sink: queue.Queue, stop: threading.Event
) -> None:
    """Thread body: put every item of ``source()`` into ``sink``, then None; errors too."""
    try:
        for item in source():
            if stop.is_set():
                return
            sink.put(item)
    except BaseException as e:  # re-raised by the consumer
        sink.put(e)
    finally:
        sink.put(None)


def _drain(items: queue.Queue) -> Iterator:
    """Items from a _forward queue until its None; re-raises a forwarded error."""
    while (item := items.get()) is not None:
        if isinstance(item, BaseException):
            raise item
        yield item


def _default_opts() -> _DecompressOpts:
    return _DecompressOpts(0, 0, b"\0" * 56)


@functools.cache
def _alignments() -> _Alignments:
    align = _Alignments()
    _check(
        _nvcomp().nvcompBatchedDeflateDecompressGetRequiredAlignments(
            _default_opts(), ctypes.byref(align)
        ),
        "alignment query",
    )
    return align


@dataclass(frozen=True)
class _DevicePart:
    """A part's compressed bytes and nvCOMP pointer arrays, queued for copy to the GPU."""

    item: _HostPart
    compressed: torch.Tensor  # uint8, the host buffer's bytes
    pointers: torch.Tensor  # int64 (4, n): src, src bytes, dst, dst bytes


def _to_device(item: _HostPart, out: torch.Tensor) -> _DevicePart:
    """Copy one part's bytes and decode descriptors on the current (copy) stream."""
    part = item.part
    dev = torch.empty(item.host.nbytes, dtype=torch.uint8, device=out.device)
    dev.copy_(torch.from_numpy(item.host), non_blocking=True)
    keep = part.compressed
    src = dev.data_ptr() + item.positions[keep] + _ZLIB_HEADER_BYTES
    dst = out.data_ptr() + part.dst_byte[keep]
    align = _alignments()
    if np.any(src % align.input) or np.any(dst % align.output):
        msg = f"chunk buffers violate nvCOMP alignment {align.input}/{align.output}"
        raise DataLoadError(msg)
    src_n = part.stored_bytes[keep] - _ZLIB_HEADER_BYTES - _ZLIB_TRAILER_BYTES
    dst_n = np.full(len(src), part.chunk_bytes, dtype=np.int64)
    pointers = torch.from_numpy(np.stack([src, src_n, dst, dst_n])).to(
        out.device, non_blocking=True
    )
    return _DevicePart(item, dev, pointers)


class _Inflater:
    """Launches nvCOMP batched Deflate decodes on one stream and checks them at the end."""

    def __init__(self: _Inflater, out: torch.Tensor, stream: torch.cuda.Stream) -> None:
        self.lib = _nvcomp()
        self.opts = _default_opts()
        self.out_bytes = out.view(-1).view(torch.uint8)
        self.stream = stream
        self.temp = torch.empty(0, dtype=torch.uint8, device=out.device)
        self.launched: list[tuple[_DevicePart, torch.Tensor, torch.Tensor]] = []

    def _temp_for(self: _Inflater, n: int, chunk_bytes: int) -> torch.Tensor:
        needed = ctypes.c_size_t(0)
        _check(
            self.lib.nvcompBatchedDeflateDecompressGetTempSize(
                n,
                chunk_bytes,
                self.opts,
                ctypes.byref(needed),
                chunk_bytes * n,
                self.stream.cuda_stream,
            ),
            "temp size query",
        )
        if needed.value > self.temp.numel():
            self.temp = torch.empty(needed.value, dtype=torch.uint8, device=self.temp.device)
        return self.temp

    def launch(self: _Inflater, part: _DevicePart) -> None:
        """Queue the decode of one part on this stream (after its copy has been ordered)."""
        meta, dev, ptr = part.item.part, part.compressed, part.pointers
        stored = ~meta.compressed
        for p, d in zip(part.item.positions[stored], meta.dst_byte[stored], strict=True):
            self.out_bytes[d : d + meta.chunk_bytes].copy_(dev[p : p + meta.chunk_bytes])
        n = ptr.shape[1]
        actual = torch.empty(n, dtype=torch.int64, device=dev.device)
        status = torch.zeros(n, dtype=torch.int32, device=dev.device)
        self.launched.append((part, actual, status))  # keeps the device buffers alive
        if n == 0:
            return
        temp = self._temp_for(n, meta.chunk_bytes)
        _check(
            self.lib.nvcompBatchedDeflateDecompressAsync(
                ptr[0].data_ptr(),
                ptr[1].data_ptr(),
                ptr[3].data_ptr(),
                actual.data_ptr(),
                n,
                temp.data_ptr(),
                temp.numel(),
                ptr[2].data_ptr(),
                self.opts,
                status.data_ptr(),
                self.stream.cuda_stream,
            ),
            "batched Deflate decode",
        )

    def finish(self: _Inflater) -> None:
        """Wait for every decode and raise if any chunk failed to inflate."""
        bad = sum(
            int((status != 0).sum()) + int((actual != part.pointers[3]).sum())
            for part, actual, status in self.launched
        )
        n = sum(status.numel() for _, _, status in self.launched)
        self.launched.clear()
        if bad:
            msg = f"nvCOMP failed to inflate {bad} of {n} HDF5 chunks"
            raise DataLoadError(msg)


def _small(f: h5py.File, key: str) -> np.ndarray:
    return np.asarray(f[key][()]).squeeze()


@dataclass(frozen=True)
class GpuOdmrStack:
    """Raw ODMR stack on the GPU, oriented exactly like ``MatlabLoader.load()``."""

    data: torch.Tensor  # (n_pol, n_frange, y, x, n_freq) float64, y flipped
    freq_ghz: np.ndarray  # (n_frange, n_freq)


def _layout(paths: list[str]) -> _StackLayout:
    with h5py.File(paths[0], "r") as first:
        if [k for k in first if "imgStack" in k] != list(_DUAL_STACKS):
            msg = "GPU reader supports two-stack (imgStack1/imgStack2) files only"
            raise DataLoadError(msg)
        rows, cols = int(_small(first, "imgNumRows")), int(_small(first, "imgNumCols"))
        freq_list = _small(first, "freqList")
        n_freqs = int(_small(first, "numFreqs")) if "numFreqs" in first else len(freq_list)
    freq = (
        np.array([freq_list[:n_freqs], freq_list[n_freqs:]])
        if n_freqs != len(freq_list)
        else np.tile(freq_list, (2, 1))
    )
    return _StackLayout(paths, rows, cols, n_freqs, freq)


def load_run_files(
    folder: str | os.PathLike[str], device: str | torch.device = "cuda"
) -> GpuOdmrStack:
    """Read every ``run_*.mat`` in ``folder`` into one GPU tensor.

    Matches ``MatlabLoader``: files sorted by name give the polarity axis, ``imgStack1``
    and ``imgStack2`` the low/high frequency ranges, and the y axis is flipped.

    Reading, host-to-device copies and decoding overlap: a reader thread fills host
    buffers batch by batch, each batch is copied on a side stream, and nvCOMP inflates it
    on the current stream while the next batch is read and copied.

    Raises:
        DataLoadError: If the files are not two-stack MATLAB v7.3 files this reader handles.
    """
    files = sorted(f for f in os.listdir(folder) if f.endswith(".mat") and "run_" in f)
    if not files:
        msg = "No valid MATLAB files found in the folder."
        raise DataLoadError(msg)
    layout = _layout([os.path.join(folder, f) for f in files])
    out = torch.empty(
        (len(layout.paths), len(_DUAL_STACKS), layout.rows, layout.cols, layout.n_freqs),
        dtype=torch.float64,
        device=device,
    )
    _fill(out, layout)
    logger.info("GPU-decoded {} run file(s) -> {}", len(layout.paths), tuple(out.shape))
    return GpuOdmrStack(data=out, freq_ghz=layout.freq / 1e9)


def _fill(out: torch.Tensor, layout: _StackLayout) -> None:
    """Read, copy and inflate every chunk into ``out``, pipelined batch by batch.

    A reader thread fills page-locked ring buffers while one CUDA worker copies each batch
    to the GPU on a side stream and queues its decode on the caller's stream, so reading,
    copying and inflating overlap. Both threads run on the GPU's NUMA node, which keeps
    the ring buffers in node-local memory.
    """
    cpus = _local_cpus(out.device)
    ring = _HostRing(_HOST_BUFFERS)
    stop = threading.Event()
    host_parts: queue.Queue = queue.Queue()
    align = int(_alignments().input)

    def read() -> Iterator[_HostPart]:
        _pin_to(cpus)
        with ThreadPoolExecutor(_READ_THREADS, initializer=_pin_to, initargs=(cpus,)) as pool:
            for part in _all_parts(layout):
                if not ring.ready:
                    ring.prefault(_ring_buffer_bytes(part, align), pool)
                yield _read_part(part, align, pool, ring)

    reader = threading.Thread(target=_forward, args=(read, host_parts, stop), daemon=True)
    reader.start()
    stream = torch.cuda.current_stream(out.device)
    try:
        with ThreadPoolExecutor(1, initializer=_pin_to, initargs=(cpus,)) as worker:
            worker.submit(_copy_and_inflate, out, stream, host_parts, ring).result()
    finally:
        stop.set()
        _unblock(host_parts)
        ring.free.put((np.empty(0, dtype=np.uint8), None))
        reader.join()
        torch.cuda.synchronize(out.device)
        ring.release()


def _copy_and_inflate(
    out: torch.Tensor, stream: torch.cuda.Stream, host_parts: queue.Queue, ring: _HostRing
) -> None:
    copy_stream = torch.cuda.Stream(out.device)
    with torch.cuda.device(out.device):
        inflater = _Inflater(out, stream)
        for item in _drain(host_parts):
            with torch.cuda.stream(copy_stream):
                on_device = _to_device(item, out)
            ring.give(item.host, copy_stream.record_event())
            stream.wait_stream(copy_stream)
            inflater.launch(on_device)
        inflater.finish()


def _unblock(items: queue.Queue) -> None:
    """Empty a queue so a producer blocked on it can see the stop flag."""
    while True:
        try:
            items.get_nowait()
        except queue.Empty:
            return
