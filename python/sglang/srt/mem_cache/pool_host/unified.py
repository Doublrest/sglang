from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager

import torch

from sglang.srt.mem_cache.device_pool_info import MHABufferInfo, PageEnvelopeBufferInfo
from sglang.srt.mem_cache.kv.memory.host_backing import _SharedPageEnvelopeHostBacking
from sglang.srt.mem_cache.pool_host._kvcacheio import require_kvcacheio_ops
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.common import make_kernel_ptr_table
from sglang.srt.utils import is_cuda, is_hip, is_xpu
from sglang.srt.utils.device import async_h2d_tensor

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()
if _is_cuda or _is_hip:
    from sgl_kernel.kvcacheio import transfer_kv_direct, transfer_kv_per_layer_mla
elif _is_xpu:
    from sglang.srt.mem_cache.pool_host._kvcacheio import (
        transfer_kv_direct,
        transfer_kv_per_layer_mla,
    )


def _capture_page_envelope(device_pool) -> PageEnvelopeBufferInfo:
    (info,) = device_pool.get_device_pool_infos()
    if not isinstance(info.buffer_info, MHABufferInfo):
        raise TypeError("Page-envelope hosts require native MHA buffer information")
    envelope = info.buffer_info.page_envelope
    if envelope is None:
        raise ValueError("Device pool has no native page-envelope description")
    envelope.validate()
    return envelope


class UnifiedPageEnvelopeHostPool(HostKVCache):
    """Host mirror that transfers complete unified-memory page envelopes."""

    if _is_xpu:
        # {io_backend: {layout: kvcacheio ops}} `_transfer_pages` calls,
        # checked at construction; keep in step with its branches.
        _kvcacheio_ops = {
            "kernel": {
                "layer_first": ("transfer_kv_per_layer_mla",),
                "page_first": ("transfer_kv_per_layer_mla",),
                "page_first_direct": ("transfer_kv_per_layer_mla",),
            },
            "direct": {
                "layer_first": ("transfer_kv_direct",),
                "page_first_direct": ("transfer_kv_direct",),
            },
        }

    stores_page_envelope = True
    storage_format_tag = "unified-token-major"

    def __init__(
        self,
        device_pool,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        *,
        mtp_draft_device_pools: Sequence = (),
        pool_label: str = "kv",
        _shared_backing: _SharedPageEnvelopeHostBacking | None = None,
        _buffer_info: PageEnvelopeBufferInfo | None = None,
    ):
        if mtp_draft_device_pools:
            raise NotImplementedError(
                "Unified page-envelope host pools do not support packed MTP draft pools."
            )

        if _buffer_info is None:
            buffer_info = _capture_page_envelope(device_pool)
        else:
            buffer_info = _buffer_info
            buffer_info.validate()
        device_page_buffer = buffer_info.pages
        if device_page_buffer.ndim != 2:
            raise ValueError(
                "Unified page-envelope buffers must have shape [pages, bytes]; "
                f"got {tuple(device_page_buffer.shape)}."
            )
        page_bytes = int(device_page_buffer.shape[1])
        if page_bytes % page_size != 0:
            raise ValueError(
                "Unified page-envelope bytes must be divisible by page_size; "
                f"got page_bytes={page_bytes}, page_size={page_size}."
            )
        if buffer_info.page_size != page_size:
            raise ValueError(
                "Unified device and host page sizes must match; "
                f"got device={buffer_info.page_size}, host={page_size}."
            )
        if layout not in {"layer_first", "page_first", "page_first_direct"}:
            raise ValueError(f"Unsupported layout: {layout}")
        if _is_xpu:
            ops = self._kvcacheio_ops
            if buffer_info.page_parts:
                ops = {
                    **ops,
                    "kernel": {
                        k: (*v, "transfer_kv_direct") for k, v in ops["kernel"].items()
                    },
                }
            require_kvcacheio_ops(pool=type(self).__name__, layout=layout, ops=ops)

        if _shared_backing is None:
            _shared_backing = _SharedPageEnvelopeHostBacking(
                device_pools=(device_pool,),
                pool_names=(pool_label,),
                buffer_infos=(buffer_info,),
                host_to_device_ratio=host_to_device_ratio,
                host_size=host_size,
                pin_memory=pin_memory,
                device=device,
                allocator_type=allocator_type,
            )

        self.device_pool = device_pool
        self.pool_label = pool_label
        self._shared_backing = _shared_backing
        self._device_page_buffer = device_page_buffer
        self._host_page_buffer_view = _shared_backing.page_buffer(pool_label)
        self._has_derived_page_parts = bool(buffer_info.page_parts)
        self._derived_part_plans: tuple[tuple[object, ...], ...] = ()
        self._uses_direct_fallback = False
        if self._has_derived_page_parts:
            device_parts = (device_page_buffer, *buffer_info.page_parts)
            host_parts = self._host_page_buffer_view.split(
                [part.shape[1] for part in device_parts], dim=1
            )
            self._derived_part_plans = self._build_derived_part_plans(
                host_parts, device_parts, pin_memory=pin_memory
            )
            self._uses_direct_fallback = (
                device_page_buffer.device.type != "cpu"
                and any(plan[2] == "direct" for plan in self._derived_part_plans)
            )
        page_bytes = buffer_info.host_page_bytes
        self.size_per_token = page_bytes // page_size
        self.item_bytes = page_bytes
        self.page_size = page_size
        self.page_num = _shared_backing.sides[pool_label].page_num
        self.device_capacity_tokens = (
            device_pool.host_capacity_tokens
            if device_pool.host_capacity_tokens is not None
            else device_pool.size
        )
        self.size = self.page_num * page_size
        self.dcp_size = 1
        self.dcp_rank = 0
        self.layout = layout
        self.pin_memory = pin_memory
        self.device = device
        self.dtype = torch.uint8
        self.allocator = _shared_backing.allocator
        self.layer_num = 1
        self.can_use_write_back_jit = False
        self.start_layer = device_pool.start_layer
        self.end_layer = device_pool.end_layer
        self.kv_buffer = (
            _shared_backing.raw
            if pool_label == _shared_backing.registration_owner
            else None
        )
        self.fd = _shared_backing.fd
        self.lock = _shared_backing.lock
        self._destroyed = False
        _shared_backing.retain(pool_label)

    @staticmethod
    def _build_derived_part_plans(
        host_parts: tuple[torch.Tensor, ...],
        device_parts: tuple[torch.Tensor, ...],
        *,
        pin_memory: bool,
    ) -> tuple[tuple[object, ...], ...]:
        plans: list[tuple[object, ...]] = []
        warmed_row_transfer = False
        for host, device_rows in zip(host_parts, device_parts, strict=True):
            if device_rows.device.type == "cpu":
                plans.append((host, device_rows, "cpu", None))
                continue
            if host.is_contiguous() and device_rows.is_contiguous():
                plans.append((host, device_rows, "contiguous", device_rows.shape[1]))
                continue
            if (
                _is_cuda
                and device_rows.device.type == "cuda"
                and not any(
                    value % 128
                    for value in (
                        host.data_ptr(),
                        device_rows.data_ptr(),
                        host.stride(0),
                        device_rows.stride(0),
                        device_rows.shape[1],
                    )
                )
            ):
                if not warmed_row_transfer:
                    from sglang.kernels.ops.kvcache.nvfp4_hicache import (
                        warmup_page_row_transfer,
                    )

                    warmup_page_row_transfer()
                    warmed_row_transfer = True
                tables = (
                    make_kernel_ptr_table(
                        [host],
                        device_rows.device,
                        host_memory_registered=pin_memory,
                    ),
                    make_kernel_ptr_table(
                        [device_rows],
                        device_rows.device,
                        host_memory_registered=False,
                    ),
                )
                plans.append((host, device_rows, "row_table", tables))
                continue
            element_bytes = device_rows.shape[1] * device_rows.element_size()
            host_stride_bytes = host.stride(0) * host.element_size()
            device_stride_bytes = device_rows.stride(0) * device_rows.element_size()
            aligned_16 = (
                host.data_ptr() % 16 == 0
                and device_rows.data_ptr() % 16 == 0
                and host_stride_bytes % 16 == 0
                and device_stride_bytes % 16 == 0
            )
            unroll = 8 if device_rows.shape[1] < 32 else None
            can_jit = False
            if aligned_16 and (_is_cuda or _is_hip):
                from sglang.kernels.ops.kvcache.hicache import (
                    TMA_STAGE_BYTES,
                    can_use_hicache_jit_kernel,
                )

                can_jit = (
                    0 < element_bytes <= TMA_STAGE_BYTES
                    and can_use_hicache_jit_kernel(
                        element_size=element_bytes,
                        unroll=unroll,
                    )
                )
            if can_jit:
                plans.append((host, device_rows, "jit", unroll))
            else:
                plans.append((host, device_rows, "direct", None))
        return tuple(plans)

    @classmethod
    def build_hybrid_swa_pool_pair(
        cls,
        *,
        device_pools: Sequence,
        host_to_device_ratio: float,
        host_size: float,
        page_size: int,
        layout: str,
        allocator_type: str,
        mtp_draft_device_pools: Sequence = (),
        pool_names: Sequence[str] = ("full", "swa"),
        pin_memory: bool = True,
        device: str = "cpu",
    ) -> tuple[HostKVCache, HostKVCache]:
        if mtp_draft_device_pools:
            raise NotImplementedError(
                "Unified page-envelope host pools do not support packed MTP draft pools."
            )
        if len(device_pools) != 2:
            raise ValueError("A hybrid-SWA host pool pair requires exactly two pools.")

        pool_names = tuple(pool_names)
        buffer_infos = tuple(_capture_page_envelope(pool) for pool in device_pools)
        backing = _SharedPageEnvelopeHostBacking(
            device_pools=device_pools,
            pool_names=pool_names,
            buffer_infos=buffer_infos,
            host_to_device_ratio=host_to_device_ratio,
            host_size=host_size,
            pin_memory=pin_memory,
            device=device,
            allocator_type=allocator_type,
        )
        host_pools = []
        try:
            for device_pool, pool_name, buffer_info in zip(
                device_pools, pool_names, buffer_infos, strict=True
            ):
                host_pools.append(
                    cls(
                        device_pool,
                        host_to_device_ratio,
                        0,
                        page_size,
                        layout,
                        pin_memory=pin_memory,
                        device=device,
                        allocator_type=allocator_type,
                        pool_label=pool_name,
                        _shared_backing=backing,
                        _buffer_info=buffer_info,
                    )
                )
        except Exception:
            for host_pool in host_pools:
                host_pool.destroy()
            backing.destroy_if_unused()
            raise
        return tuple(host_pools)

    def get_size_per_token(self):
        return self.size_per_token

    def get_ksize_per_token(self):
        return self.size_per_token

    @property
    def shared_allocation_domain(self):
        return self._shared_backing

    def init_kv_buffer(self):
        return self._host_page_buffer_view

    def get_hybrid_pool_buffer(self):
        if self.pool_label == self._shared_backing.registration_owner:
            return [self._shared_backing.raw]
        return []

    def supports_storage_backend(self, backend: str) -> bool:
        return not self._has_derived_page_parts

    def clear(self) -> None:
        self._shared_backing.clear(self.pool_label)

    def available_size(self):
        return self._shared_backing.available_size(self.pool_label)

    def alloc(self, need_size: int) -> torch.Tensor | None:
        return self._shared_backing.alloc(self.pool_label, need_size)

    def free(self, indices: torch.Tensor) -> int:
        return self._shared_backing.free(self.pool_label, indices)

    def prepare_transfer_indices(
        self, host_indices, device_indices, io_backend
    ) -> tuple[torch.Tensor, torch.Tensor]:
        host_indices = self._shared_backing.translate_indices(
            self.pool_label, host_indices
        )
        if io_backend == "kernel":
            if self._uses_direct_fallback:
                return host_indices.cpu(), device_indices.cpu()
            if not host_indices.is_cuda:
                host_indices = async_h2d_tensor(
                    host_indices, device=self._device_page_buffer.device
                )
            return host_indices, device_indices
        if io_backend == "direct":
            if self.layout == "layer_first":
                device_indices = device_indices.cpu()
                host_indices, order = host_indices.sort()
                return host_indices, device_indices.index_select(0, order)
            if self.layout == "page_first_direct":
                return host_indices, device_indices.cpu()
            raise ValueError(
                f"Unsupported layout {self.layout!r} for io backend 'direct'"
            )
        if io_backend == "kernel_ascend":
            return host_indices, device_indices.cpu()
        raise ValueError(f"Unsupported io backend: {io_backend}")

    def peer_write_indices(self, indices: torch.Tensor) -> torch.Tensor:
        # Physical ids stay valid only while the peer-write gate keeps the
        # backing from compacting.
        return self._shared_backing.translate_indices(self.pool_label, indices)

    def set_peer_write_gate(self, gate) -> None:
        self._shared_backing.set_peer_write_gate(gate)

    @property
    def peer_writes_gated(self) -> bool:
        """Whether a peer-write gate keeps compaction from moving the pages
        `peer_write_indices` names while a transfer peer may write them."""
        return self._shared_backing.peer_writes_gated

    def peer_write_buf_info(self) -> tuple[int, int, int]:
        """(pointer, bytes, page bytes) of the region `peer_write_indices`
        address: this pool's page view of the shared backing."""
        side = self._shared_backing.sides[self.pool_label]
        raw = self._shared_backing.raw
        return raw.data_ptr(), raw.nbytes, side.page_bytes

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self.kv_buffer = None
        self._host_page_buffer_view = None
        self._derived_part_plans = ()
        self._shared_backing.release(self.pool_label)

    def _to_page_indices(self, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.to(dtype=torch.int64)
        if indices.numel() == 0:
            return indices
        if indices.numel() % self.page_size != 0:
            raise ValueError(
                "Unified page-envelope transfer index count must be page-aligned; "
                f"got {indices.numel()} indices for page_size={self.page_size}."
            )
        grouped = indices.reshape(-1, self.page_size)
        # Device indices are produced by the page allocator. Validating every
        # value here would turn both reductions into host-device synchronizations
        # on every offload. Keep the full check for CPU/debug inputs while the
        # hot CUDA/ROCm path relies on that allocator invariant.
        if indices.device.type == "cpu":
            offsets = torch.arange(self.page_size, dtype=torch.int64)
            if bool(torch.any(grouped[:, 0] % self.page_size != 0)) or not torch.equal(
                grouped, grouped[:, :1] + offsets
            ):
                raise ValueError("Unified page-envelope transfers require whole pages.")
        return grouped[:, 0] // self.page_size

    def _has_transfer_indices(
        self, host_indices: torch.Tensor | None, device_indices: torch.Tensor | None
    ) -> bool:
        if host_indices is None or device_indices is None:
            return False
        if host_indices.numel() != device_indices.numel():
            raise ValueError(
                "Unified page-envelope transfer index size mismatch: "
                f"host={host_indices.numel()}, device={device_indices.numel()}."
            )
        return host_indices.numel() > 0

    def _transfer_pages(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        src_pages: torch.Tensor,
        dst_pages: torch.Tensor,
        io_backend: str,
    ) -> None:
        if io_backend not in {"kernel", "direct"}:
            raise ValueError(f"Unsupported io_backend: {io_backend}")
        if self._device_page_buffer.device.type == "cpu":
            dst.index_copy_(0, dst_pages, src.index_select(0, src_pages))
            return

        if not (_is_cuda or _is_hip or _is_xpu):
            raise RuntimeError(
                "Unified page-envelope transfers require a CUDA, ROCm or XPU device."
            )
        if io_backend == "kernel":
            transfer_kv_per_layer_mla(
                src=src,
                dst=dst,
                src_indices=src_pages,
                dst_indices=dst_pages,
                item_size=self.item_bytes,
            )
        else:
            transfer_kv_direct(
                src_layers=[src],
                dst_layers=[dst],
                src_indices=src_pages,
                dst_indices=dst_pages,
                page_size=1,
            )

    def _transfer_derived_parts(
        self,
        host_pages: torch.Tensor,
        device_pages: torch.Tensor,
        io_backend: str,
        *,
        load: bool,
    ) -> None:
        if io_backend not in {"kernel", "direct"}:
            raise ValueError(f"Unsupported io_backend: {io_backend}")
        if self._device_page_buffer.device.type == "cpu":
            for host, device_rows, _, _ in self._derived_part_plans:
                src, dst = (host, device_rows) if load else (device_rows, host)
                src_pages, dst_pages = (
                    (host_pages, device_pages) if load else (device_pages, host_pages)
                )
                dst.index_copy_(0, dst_pages, src.index_select(0, src_pages))
            return

        if not (_is_cuda or _is_hip or _is_xpu):
            raise RuntimeError(
                "Unified page-envelope transfers require a CUDA, ROCm or XPU device."
            )
        if io_backend == "direct" or self._uses_direct_fallback:
            host_cpu = (
                host_pages if host_pages.device.type == "cpu" else host_pages.cpu()
            )
            device_cpu = (
                device_pages
                if device_pages.device.type == "cpu"
                else device_pages.cpu()
            )
            src_pages, dst_pages = (
                (host_cpu, device_cpu) if load else (device_cpu, host_cpu)
            )
            for host, device_rows, _, _ in self._derived_part_plans:
                src, dst = (host, device_rows) if load else (device_rows, host)
                transfer_kv_direct(
                    src_layers=[src],
                    dst_layers=[dst],
                    src_indices=src_pages,
                    dst_indices=dst_pages,
                    page_size=1,
                )
            return

        src_pages, dst_pages = (
            (host_pages, device_pages) if load else (device_pages, host_pages)
        )
        for host, device_rows, mode, payload in self._derived_part_plans:
            src, dst = (host, device_rows) if load else (device_rows, host)
            if mode == "contiguous":
                transfer_kv_per_layer_mla(
                    src=src,
                    dst=dst,
                    src_indices=src_pages,
                    dst_indices=dst_pages,
                    item_size=payload,
                )
            elif mode == "row_table":
                from sglang.kernels.ops.kvcache.nvfp4_hicache import (
                    transfer_page_rows,
                )

                for table in payload:
                    table.record_stream(torch.cuda.current_stream())
                transfer_page_rows(
                    *payload,
                    host_pages,
                    device_pages,
                    host_stride=host.stride(0),
                    device_stride=device_rows.stride(0),
                    row_bytes=device_rows.shape[1],
                    load=load,
                )
            else:
                from sglang.kernels.ops.kvcache.hicache import (
                    transfer_hicache_one_layer_mla,
                )

                transfer_hicache_one_layer_mla(
                    dst,
                    dst_pages,
                    src,
                    src_pages,
                    element_dim=device_rows.shape[1],
                    unroll=payload,
                )

    @contextmanager
    def _direct_transfer(self, host_indices, device_indices, io_backend):
        device = self._device_page_buffer.device
        self._shared_backing.acquire_layout()
        finish_event = None
        transfer_key = None
        try:
            yield self.prepare_transfer_indices(
                host_indices, device_indices, io_backend
            )
            if device.type != "cpu":
                device_module = torch.get_device_module(device)
                finish_event = device_module.Event()
                finish_event.record()
                # XPU streams have no cuda_stream; stream_id exists on both.
                transfer_key = ("direct", device_module.current_stream().stream_id)
        except Exception:
            if device.type != "cpu":
                torch.get_device_module(device).current_stream().synchronize()
            raise
        finally:
            self._shared_backing.release_layout(finish_event, transfer_key)

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        with self._direct_transfer(host_indices, device_indices, io_backend) as (
            host_indices,
            device_indices,
        ):
            self.backup_from_device_all_layer_physical(
                device_pool, host_indices, device_indices, io_backend
            )

    def backup_from_device_all_layer_physical(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        device_pages = self._to_page_indices(device_indices)
        host_pages = self._to_page_indices(host_indices)
        if not self._has_derived_page_parts:
            self._transfer_pages(
                self._device_page_buffer,
                self._host_page_buffer_view,
                device_pages,
                host_pages,
                io_backend,
            )
            return
        self._transfer_derived_parts(host_pages, device_pages, io_backend, load=False)

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        if is_draft:
            raise NotImplementedError(
                "Unified page-envelope host pools do not contain draft KV."
            )
        if layer_id != 0 or not self._has_transfer_indices(
            host_indices, device_indices
        ):
            return
        with self._direct_transfer(host_indices, device_indices, io_backend) as (
            host_indices,
            device_indices,
        ):
            self.load_to_device_per_layer_physical(
                device_pool,
                host_indices,
                device_indices,
                layer_id,
                io_backend,
                is_draft=is_draft,
            )

    def load_to_device_per_layer_physical(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        if is_draft:
            raise NotImplementedError(
                "Unified page-envelope host pools do not contain draft KV."
            )
        if layer_id != 0 or not self._has_transfer_indices(
            host_indices, device_indices
        ):
            return
        host_pages = self._to_page_indices(host_indices)
        device_pages = self._to_page_indices(device_indices)
        if not self._has_derived_page_parts:
            self._transfer_pages(
                self._host_page_buffer_view,
                self._device_page_buffer,
                host_pages,
                device_pages,
                io_backend,
            )
            return
        self._transfer_derived_parts(host_pages, device_pages, io_backend, load=True)

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        with self._shared_backing.layout_lease():
            physical = self._shared_backing.translate_index(self.pool_label, int(index))
            page = self._host_page_buffer_view[physical // self.page_size]
            return page.flatten() if flat else page.view(1, self.item_bytes)

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(
            self.item_bytes,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        )

    def get_page_buffer_element_size(self, split_factor: int = 1) -> int:
        if split_factor != 1:
            raise ValueError(
                "Unified page-envelope host pools do not support split-head metadata."
            )
        return self.item_bytes

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        with self._shared_backing.layout_lease():
            physical = self._shared_backing.translate_index(self.pool_label, int(index))
            page = data_page.view(self.dtype).reshape(self.item_bytes)
            self._host_page_buffer_view[physical // self.page_size].copy_(page)

    def get_page_buffer_meta(self, indices):
        physical = self._shared_backing.translate_indices(self.pool_label, indices)
        pages = self._to_page_indices(physical).tolist()
        base_ptr = self._host_page_buffer_view.data_ptr()
        ptrs = [base_ptr + int(page) * self.item_bytes for page in pages]
        return ptrs, [self.item_bytes] * len(ptrs)

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        buffer = self._host_page_buffer_view
        return (
            buffer.data_ptr() % page_size_bytes == 0
            and self.item_bytes % page_size_bytes == 0
        )
