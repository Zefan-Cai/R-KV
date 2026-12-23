"""CPU unit tests for the Mini-SGLang ``RKVCompressor`` integration glue.

GPU-free: ``rkv/integration.py`` only imports ``minisgl`` under
``TYPE_CHECKING``, so it is loaded by file path behind placeholder
``minisgl`` packages (the loader pattern of
``SGLang/tests/test_rkv_prefill_integration.py``) and the suite runs
without the serving stack. ``R1KV.update_kv`` is replaced with a
deterministic stub so the tests pin the compressor's own behaviour: the
per-(request, layer) in-place compaction through the page table, the
last-layer free-slot accounting, the silent no-query-window skip, and
the opt-in ``collect_stats`` diagnostics.

Run directly::

    python Mini-SGLang/tests/test_rkv_compressor_stats.py
"""

import importlib.util
import os
import sys
import types
import unittest

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_RKV_DIR = os.path.abspath(os.path.join(_HERE, "..", "rkv"))


def _load_by_path(dotted_name, file_path):
    spec = importlib.util.spec_from_file_location(dotted_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[dotted_name] = module
    spec.loader.exec_module(module)
    return module


# Placeholder packages so integration.py's relative ``from .algo import
# R1KV`` resolves to the source algorithm module and its TYPE_CHECKING
# imports stay inert, independent of any installed minisgl.
for _pkg in ("minisgl", "minisgl.core", "minisgl.kvcache", "minisgl.rkv"):
    if _pkg not in sys.modules:
        _ph = types.ModuleType(_pkg)
        _ph.__path__ = []
        sys.modules[_pkg] = _ph

_load_by_path("minisgl.rkv.algo", os.path.join(_RKV_DIR, "algo.py"))
_integration = _load_by_path(
    "minisgl.rkv.integration", os.path.join(_RKV_DIR, "integration.py")
)

RKVConfig = _integration.RKVConfig
RKVCompressor = _integration.RKVCompressor


# --------------------------------------------------------------------------- #
# Minimal mocks                                                                #
# --------------------------------------------------------------------------- #
class MockKVCachePool:
    """Per-layer flat ``(num_slots, kv_heads, head_dim)`` K/V pools."""

    def __init__(self, num_layers, num_slots, kv_heads, head_dim):
        self.k_caches = [
            torch.randn(num_slots, kv_heads, head_dim) for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.randn(num_slots, kv_heads, head_dim) for _ in range(num_layers)
        ]

    def k_cache(self, layer_id):
        return self.k_caches[layer_id]

    def v_cache(self, layer_id):
        return self.v_caches[layer_id]


class MockReq:
    def __init__(self, uid, table_idx, kv_len):
        self.uid = uid
        self.table_idx = table_idx
        self.kv_len = kv_len


class MockBatch:
    def __init__(self, reqs):
        self.is_prefill = False
        self.padded_reqs = reqs


# --------------------------------------------------------------------------- #
# Deterministic scenario                                                       #
# --------------------------------------------------------------------------- #
NUM_LAYERS = 2
KV_HEADS = 2
Q_HEADS = 2
HEAD_DIM = 8
NUM_SLOTS = 48
BUDGET = 8
BUFFER = 2
KEEP = 8  # tokens the stubbed update_kv keeps
UID_A, UID_B = 1, 2
LEN_A, LEN_B = 16, 12  # both above budget + buffer = 10
# Non-contiguous slot allocations so the page-table gather/scatter is real.
SLOTS_A = [3, 41, 7, 13, 2, 26, 9, 18, 5, 33, 11, 30, 21, 14, 38, 6]
SLOTS_B = [16, 28, 19, 35, 22, 44, 25, 31, 37, 40, 47, 12]


def _make_scenario(collect_stats, seed=1234):
    """Two decode requests over two layers; identical for any flag value."""
    torch.manual_seed(seed)
    cfg = RKVConfig(
        enabled=True,
        budget=BUDGET,
        buffer=BUFFER,
        window_size=4,
        collect_stats=collect_stats,
    )
    comp = RKVCompressor(cfg, NUM_LAYERS)
    pool = MockKVCachePool(NUM_LAYERS, NUM_SLOTS, KV_HEADS, HEAD_DIM)
    page_table = torch.zeros(4, LEN_A, dtype=torch.int32)
    page_table[0, :LEN_A] = torch.tensor(SLOTS_A, dtype=torch.int32)
    page_table[1, :LEN_B] = torch.tensor(SLOTS_B, dtype=torch.int32)
    req_a = MockReq(UID_A, 0, LEN_A)
    req_b = MockReq(UID_B, 1, LEN_B)
    batch = MockBatch([req_a, req_b])

    # Deterministic stub: keep the LAST `KEEP` tokens (a non-prefix set,
    # so the in-place relocation through the page table is observable).
    def stub_update_kv(keys, queries, values):
        return (
            keys[:, :, -KEEP:, :].contiguous(),
            values[:, :, -KEEP:, :].contiguous(),
        )

    comp.r1kv.update_kv = stub_update_kv

    # Query windows recorded through the compressor's own API: A on both
    # layers, B on layer 1 only, so B exercises the no-window skip on
    # layer 0.
    comp.update_query_buffer(
        torch.randn(1, Q_HEADS, HEAD_DIM), MockBatch([req_a]), 0
    )
    comp.update_query_buffer(torch.randn(2, Q_HEADS, HEAD_DIM), batch, 1)
    return types.SimpleNamespace(
        comp=comp, pool=pool, page_table=page_table, batch=batch
    )


def _run_two_layers(scenario):
    return [
        scenario.comp.maybe_compress(
            layer_id, scenario.pool, scenario.page_table, scenario.batch
        )
        for layer_id in range(NUM_LAYERS)
    ]


# --------------------------------------------------------------------------- #
# Tests                                                                        #
# --------------------------------------------------------------------------- #
class TestStatsGroundTruth(unittest.TestCase):
    """collect_stats on: aggregates/events match hand-computed truth."""

    def test_per_layer_aggregates_and_events(self):
        scenario = _make_scenario(True)
        new_lens = _run_two_layers(scenario)

        # B is skipped on layer 0 (no window) so keeps its source length;
        # both compress on layer 1.
        self.assertEqual(new_lens[0], [KEEP, LEN_B])
        self.assertEqual(new_lens[1], [KEEP, KEEP])

        # Layer 0: A compressed 16 -> 8; B skipped for a missing window.
        self.assertEqual(
            scenario.comp.layer_stats[0],
            {
                "compressions": 1,
                "tokens_in": LEN_A,
                "tokens_kept": KEEP,
                "tokens_evicted": LEN_A - KEEP,
                "skipped_no_window": 1,
                "compression_ratio": LEN_A / KEEP,
            },
        )
        # Layer 1: A 16 -> 8 and B 12 -> 8, reported as one entry.
        self.assertEqual(
            scenario.comp.layer_stats[1],
            {
                "compressions": 2,
                "tokens_in": LEN_A + LEN_B,
                "tokens_kept": 2 * KEEP,
                "tokens_evicted": (LEN_A - KEEP) + (LEN_B - KEEP),
                "skipped_no_window": 0,
                "compression_ratio": (LEN_A + LEN_B) / (2 * KEEP),
            },
        )

        # Raw events, in occurrence order.
        self.assertEqual(
            scenario.comp.stats_events,
            [
                {
                    "uid": UID_A,
                    "layer_id": 0,
                    "source_len": LEN_A,
                    "new_len": KEEP,
                    "tokens_evicted": LEN_A - KEEP,
                    "compression_ratio": LEN_A / KEEP,
                },
                {
                    "uid": UID_A,
                    "layer_id": 1,
                    "source_len": LEN_A,
                    "new_len": KEEP,
                    "tokens_evicted": LEN_A - KEEP,
                    "compression_ratio": LEN_A / KEEP,
                },
                {
                    "uid": UID_B,
                    "layer_id": 1,
                    "source_len": LEN_B,
                    "new_len": KEEP,
                    "tokens_evicted": LEN_B - KEEP,
                    "compression_ratio": LEN_B / KEEP,
                },
            ],
        )

    def test_inplace_relocation_and_free_slots(self):
        scenario = _make_scenario(True)
        before = [
            (k.clone(), v.clone())
            for k, v in zip(scenario.pool.k_caches, scenario.pool.v_caches)
        ]
        _run_two_layers(scenario)

        k0, v0 = before[0]
        # Layer 0, request A: the stub keeps the LAST `KEEP` tokens, so
        # the first KEEP slots of A's allocation receive the old tail
        # values (gathered/scattered through the page table).
        for j in range(KEEP):
            dst, src = SLOTS_A[j], SLOTS_A[LEN_A - KEEP + j]
            self.assertTrue(torch.equal(scenario.pool.k_caches[0][dst], k0[src]))
            self.assertTrue(torch.equal(scenario.pool.v_caches[0][dst], v0[src]))
        # Request B has no layer-0 window: every one of its rows is
        # untouched on layer 0 (the existing skip branch's behaviour).
        for s in SLOTS_B:
            self.assertTrue(torch.equal(scenario.pool.k_caches[0][s], k0[s]))
            self.assertTrue(torch.equal(scenario.pool.v_caches[0][s], v0[s]))

        k1, v1 = before[1]
        # Layer 1: B compressed in place too.
        for j in range(KEEP):
            dst, src = SLOTS_B[j], SLOTS_B[LEN_B - KEEP + j]
            self.assertTrue(torch.equal(scenario.pool.k_caches[1][dst], k1[src]))
            self.assertTrue(torch.equal(scenario.pool.v_caches[1][dst], v1[src]))

        # Only the last layer enqueues freed slots, in batch order.
        freed = scenario.comp.drain_pending_free_slots()
        self.assertEqual(freed.tolist(), SLOTS_A[KEEP:] + SLOTS_B[KEEP:])
        self.assertIsNone(scenario.comp.drain_pending_free_slots())

    def test_below_trigger_records_nothing(self):
        scenario = _make_scenario(True)
        small = MockReq(3, 2, BUDGET + BUFFER - 1)  # below the trigger
        result = scenario.comp.maybe_compress(
            0, scenario.pool, scenario.page_table, MockBatch([small])
        )
        self.assertIsNone(result)
        self.assertEqual(scenario.comp.stats_events, [])
        self.assertEqual(scenario.comp.layer_stats, {})


class TestStatsDisabledByDefault(unittest.TestCase):
    """Flag off: nothing recorded; behaviour byte-identical to flag on."""

    def test_default_config_is_off(self):
        self.assertFalse(RKVConfig().collect_stats)

    def test_off_records_nothing_and_matches_on_byte_for_byte(self):
        off = _make_scenario(False)
        on = _make_scenario(True)
        new_lens_off = _run_two_layers(off)
        new_lens_on = _run_two_layers(on)

        # Nothing is recorded when the flag is off.
        self.assertEqual(off.comp.stats_events, [])
        self.assertEqual(off.comp.layer_stats, {})

        # The instrumentation does not perturb eviction: identical pool
        # tensors, identical returned new_lens, identical freed slots.
        self.assertEqual(new_lens_off, new_lens_on)
        for layer in range(NUM_LAYERS):
            self.assertTrue(
                torch.equal(off.pool.k_caches[layer], on.pool.k_caches[layer])
            )
            self.assertTrue(
                torch.equal(off.pool.v_caches[layer], on.pool.v_caches[layer])
            )
        freed_off = off.comp.drain_pending_free_slots()
        freed_on = on.comp.drain_pending_free_slots()
        self.assertTrue(torch.equal(freed_off, freed_on))

        # ... while the flag-on run did record the same compressions.
        self.assertEqual(len(on.comp.stats_events), 3)
        self.assertEqual(set(on.comp.layer_stats), {0, 1})


class TestResetStats(unittest.TestCase):
    def test_reset_zeroes_aggregates_and_reaccumulates(self):
        scenario = _make_scenario(True)
        _run_two_layers(scenario)
        self.assertEqual(len(scenario.comp.stats_events), 3)
        self.assertEqual(set(scenario.comp.layer_stats), {0, 1})

        scenario.comp.drain_pending_free_slots()
        scenario.comp.reset_stats()
        self.assertEqual(scenario.comp.stats_events, [])
        self.assertEqual(scenario.comp.layer_stats, {})

        # Subsequent compressions accumulate only new events, on a clean
        # slate: the same per-layer ground truth as a fresh run.
        _run_two_layers(scenario)
        self.assertEqual(len(scenario.comp.stats_events), 3)
        self.assertEqual(scenario.comp.layer_stats[0]["compressions"], 1)
        self.assertEqual(scenario.comp.layer_stats[0]["skipped_no_window"], 1)
        self.assertEqual(scenario.comp.layer_stats[1]["compressions"], 2)
        self.assertEqual(
            scenario.comp.layer_stats[1]["tokens_evicted"],
            (LEN_A - KEEP) + (LEN_B - KEEP),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
