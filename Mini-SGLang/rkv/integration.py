"""Mini-SGLang integration helpers for the R-KV compressor.

The :class:`RKVCompressor` glues the pure-algorithm :class:`R1KV` against
Mini-SGLang's paged KV cache pool. It is intentionally backend-agnostic:
the attention layer calls :meth:`update_query_buffer` before forwarding
into FA/FlashInfer/TRT-LLM, and :meth:`maybe_compress` after each layer
finishes attention. Compression is per ``(uid, layer_id)`` so each
layer's K/V is scored against its own recent queries. See
``docs/RKV.md`` for the full wiring contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .algo import R1KV

if TYPE_CHECKING:
    from minisgl.core import Batch
    from minisgl.kvcache import BaseKVCachePool


@dataclass(frozen=True)
class RKVConfig:
    """User-facing knobs that mirror the HuggingFace R-KV reference."""

    enabled: bool = False
    budget: int = 1024
    buffer: int = 128
    window_size: int = 8
    kernel_size: int = 7
    mix_lambda: float = 0.07
    retain_ratio: float = 0.1
    retain_direction: str = "last"
    # Opt-in eviction diagnostics collected by :class:`RKVCompressor`.
    # Off by default; purely observational — enabling it never changes
    # which tokens are evicted or the compaction itself.
    collect_stats: bool = False

    def make_r1kv(self) -> R1KV | None:
        if not self.enabled:
            return None
        return R1KV(
            budget=self.budget,
            window_size=self.window_size,
            kernel_size=self.kernel_size,
            mix_lambda=self.mix_lambda,
            retain_ratio=self.retain_ratio,
            retain_direction=self.retain_direction,
        )


class RKVCompressor:
    """Per-(uid, layer_id) R-KV driver against a paged KV cache pool.

    The driver maintains one sliding query window per ``(uid, layer_id)``
    pair because the projection that produces ``q`` is layer-specific.
    Compression triggers when ``req.device_len > budget + buffer`` and
    always compacts the kept K/V into the first ``budget`` slots of the
    request's page allocation, so every layer ends a step at the same
    ``device_len`` and the shared page table stays in sync.

    Compression schedule per step:

    1. ``AttentionLayer`` calls :meth:`update_query_buffer` *before*
       invoking the attention backend, so the buffer reflects the
       queries used to attend over this step's K/V.
    2. ``AttentionLayer`` calls :meth:`maybe_compress` *after* the
       backend has stored this step's K/V into the cache. The cache for
       this layer is compacted in place.
    3. On the *last* layer only, ``AttentionLayer`` updates each
       request's ``device_len`` / ``cached_len`` from the returned
       ``new_lens``, so the scheduler rebuilds metadata with the
       shorter cache lengths on the next step.
    """

    def __init__(self, config: RKVConfig, num_layers: int) -> None:
        self.config = config
        self.num_layers = num_layers
        self.r1kv = config.make_r1kv()
        # (uid, layer_id) -> (num_qo_heads, window, head_dim) cached
        # query slice. Stored on the query tensor's original device.
        self._query_buffer: dict[tuple[int, int], torch.Tensor] = {}
        # Slot indices dropped by compression that should be returned to
        # the cache manager's free pool. Populated by maybe_compress and
        # drained by the scheduler after each forward.
        self._pending_free_slots: list[torch.Tensor] = []
        # Opt-in diagnostics (config.collect_stats). ``layer_stats`` maps
        # layer_id -> cumulative aggregates; ``stats_events`` holds one
        # entry per (uid, layer_id) compression in occurrence order.
        # Both stay empty unless the flag is set.
        self.layer_stats: dict[int, dict[str, float]] = {}
        self.stats_events: list[dict[str, float]] = []

    @property
    def is_enabled(self) -> bool:
        return self.r1kv is not None

    # ------------------------------------------------------------------
    # query buffer maintenance
    # ------------------------------------------------------------------
    def update_query_buffer(
        self, q: torch.Tensor, batch: "Batch", layer_id: int
    ) -> None:
        """Stash the last ``window_size`` queries from this forward step.

        ``q`` is the per-token query tensor *after* the QK projection and
        rotary embedding, immediately before the attention kernel call.
        Shape is ``(total_tokens, num_qo_heads, head_dim)`` in
        Mini-SGLang's convention.
        """
        if self.r1kv is None:
            return
        win = self.config.window_size
        reqs = list(batch.padded_reqs)
        if batch.is_prefill:
            offset = 0
            for req in reqs:
                ext = req.extend_len
                if ext <= 0:
                    continue
                end = offset + ext
                tail = q[max(offset, end - win) : end].detach()
                # (window, num_qo_heads, head_dim) -> (num_qo_heads, window, head_dim)
                self._query_buffer[(req.uid, layer_id)] = (
                    tail.permute(1, 0, 2).contiguous()
                )
                offset = end
            return
        # decode: one token per request
        for i, req in enumerate(reqs):
            cur = q[i : i + 1].detach().permute(1, 0, 2).contiguous()
            key = (req.uid, layer_id)
            prev = self._query_buffer.get(key)
            if prev is None:
                self._query_buffer[key] = cur
            else:
                merged = torch.cat([prev.to(cur.device), cur], dim=1)
                self._query_buffer[key] = merged[:, -win:, :].contiguous()

    def drop_request(self, uid: int) -> None:
        for key in list(self._query_buffer):
            if key[0] == uid:
                self._query_buffer.pop(key, None)

    # ------------------------------------------------------------------
    # compression
    # ------------------------------------------------------------------
    def maybe_compress(
        self,
        layer_id: int,
        kvcache: "BaseKVCachePool",
        page_table: torch.Tensor,
        batch: "Batch",
    ) -> list[int] | None:
        """Compress each request's KV cache for ``layer_id`` if oversized.

        Returns a list of new per-request cache lengths (same order as
        ``batch.padded_reqs``) when at least one request was compressed,
        or ``None`` when R-KV is disabled / the batch is in prefill
        mode / no request crossed the trigger threshold.

        The cache is compacted in place: the kept K/V are written into
        the first ``new_len`` slots of each request's page allocation,
        so the page table itself does not move. The caller is
        responsible for accumulating ``kv_len - new_len`` into the
        request's ``num_dropped_tokens`` exactly once per step
        (typically on the last layer); ``device_len``/``cached_len``
        remain logical token counts so positions and the stop condition
        are unaffected.

        When ``config.collect_stats`` is enabled, each compression and
        each no-query-window skip is recorded on ``self.layer_stats`` /
        ``self.stats_events`` (see :meth:`reset_stats`).
        """
        if self.r1kv is None or batch.is_prefill:
            return None

        trigger_len = self.r1kv.budget + self.config.buffer
        k_cache = kvcache.k_cache(layer_id)
        v_cache = kvcache.v_cache(layer_id)
        num_kv_heads = k_cache.shape[-2]
        head_dim = k_cache.shape[-1]
        flat_k = k_cache.reshape(-1, num_kv_heads, head_dim)
        flat_v = v_cache.reshape(-1, num_kv_heads, head_dim)

        any_compressed = False
        new_lens: list[int] = []
        reqs = list(batch.padded_reqs)
        for req in reqs:
            # Physical KV length: logical device_len minus tokens already
            # dropped by earlier compressions.
            source_len = req.kv_len
            if source_len <= trigger_len:
                new_lens.append(source_len)
                continue

            slots = page_table[req.table_idx, :source_len].long()
            keys = (
                flat_k.index_select(0, slots)
                .permute(1, 0, 2)
                .unsqueeze(0)
                .contiguous()
            )
            values = (
                flat_v.index_select(0, slots)
                .permute(1, 0, 2)
                .unsqueeze(0)
                .contiguous()
            )

            queries = self._query_buffer.get((req.uid, layer_id))
            if queries is None:
                # Without a recorded window we have nothing to score
                # against; skip this request rather than guessing.
                new_lens.append(source_len)
                if self.config.collect_stats:
                    self._record_skip(layer_id)
                continue
            queries = queries.unsqueeze(0).to(device=keys.device, dtype=keys.dtype)

            new_keys, new_values = self.r1kv.update_kv(keys, queries, values)
            new_len = new_keys.size(-2)
            if self.config.collect_stats:
                self._record_compression(layer_id, req.uid, source_len, new_len)
            dst = slots[:new_len]
            flat_k[dst] = new_keys.squeeze(0).permute(1, 0, 2)
            flat_v[dst] = new_values.squeeze(0).permute(1, 0, 2)
            new_lens.append(new_len)
            if new_len < source_len:
                any_compressed = True
                # Only the last layer enqueues slots for the page pool;
                # earlier layers also compress in place but the K/V of
                # all layers share the same page_table, so the slots
                # only become free once every layer has compressed.
                if layer_id == self.num_layers - 1:
                    self._pending_free_slots.append(slots[new_len:].to(torch.int32))
        return new_lens if any_compressed else None

    # ------------------------------------------------------------------
    # opt-in statistics
    # ------------------------------------------------------------------
    @staticmethod
    def _new_layer_stats() -> dict[str, float]:
        return {
            "compressions": 0,
            "tokens_in": 0,
            "tokens_kept": 0,
            "tokens_evicted": 0,
            "skipped_no_window": 0,
            "compression_ratio": 0.0,
        }

    def _record_compression(
        self, layer_id: int, uid: int, source_len: int, new_len: int
    ) -> None:
        evicted = source_len - new_len
        self.stats_events.append(
            {
                "uid": uid,
                "layer_id": layer_id,
                "source_len": source_len,
                "new_len": new_len,
                "tokens_evicted": evicted,
                "compression_ratio": source_len / new_len,
            }
        )
        agg = self.layer_stats.setdefault(layer_id, self._new_layer_stats())
        agg["compressions"] += 1
        agg["tokens_in"] += source_len
        agg["tokens_kept"] += new_len
        agg["tokens_evicted"] += evicted
        agg["compression_ratio"] = agg["tokens_in"] / agg["tokens_kept"]

    def _record_skip(self, layer_id: int) -> None:
        agg = self.layer_stats.setdefault(layer_id, self._new_layer_stats())
        agg["skipped_no_window"] += 1

    def reset_stats(self) -> None:
        """Zero every per-layer aggregate and clear the event list.

        Subsequent compressions accumulate only new events on a clean
        slate. Does not touch the query buffer or pending free slots.
        """
        self.layer_stats.clear()
        self.stats_events.clear()

    def drain_pending_free_slots(self) -> torch.Tensor | None:
        """Return and clear the pending free-slot indices.

        The scheduler should call this after each forward and pass the
        returned tensor (if any) to ``CacheManager._free`` so the
        compressed tail slots become visible to other requests.
        """
        if not self._pending_free_slots:
            return None
        merged = torch.cat(self._pending_free_slots)
        self._pending_free_slots.clear()
        return merged
