# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic unittest suite for edge-hw-0002 Zero-Allocation COBS-Framed
Telemetry Wire Protocol with Dual-CRC32C Integrity and Monotonic Replay Window.
"""
from __future__ import annotations

import random
import tracemalloc
import unittest

from benchmark import run_benchmark
from wire_protocol import (
    COBSError,
    ReplayStatus,
    ReplayWindow,
    ZeroAllocDecoder,
    ZeroAllocEncoder,
    cobs_decode_into,
    cobs_encode_into,
    crc32c,
)


class TestWireProtocol(unittest.TestCase):
    def test_crc32c_rfc3720_and_dual_crc_isolation(self) -> None:
        # RFC 3720 / iSCSI check vector
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)

        enc = ZeroAllocEncoder(max_payload=256)
        dec = ZeroAllocDecoder(max_payload=256, window_size=64)

        w1 = enc.encode_bytes(msg_type=7, seq_num=10, payload=b"\x00telemetry\x00test", flags=3, channel_id=2)
        frames = dec.feed_bytes(w1)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].seq_num, 10)
        self.assertEqual(frames[0].payload, b"\x00telemetry\x00test")

        # 1. Corrupt nonzero header data byte -> COBS decodes cleanly, err_header_crc catches
        bad_hdr = bytearray(
            enc.encode_bytes(msg_type=0x0101, seq_num=0x11223344, payload=b"hello world", flags=3, channel_id=0x0102)
        )
        bad_hdr[3] ^= 0x01
        if bad_hdr[3] == 0:
            bad_hdr[3] = 0x02
        self.assertEqual(dec.feed_bytes(bad_hdr), [])
        self.assertEqual(dec.err_header_crc, 1)

        # 2. Corrupt payload byte -> header CRC passes, err_payload_crc catches
        bad_pay = bytearray(
            enc.encode_bytes(
                msg_type=0x0101,
                seq_num=0x11223345,
                payload=b"hello world payload data",
                flags=3,
                channel_id=0x0102,
            )
        )
        bad_pay[22] ^= 0x04
        if bad_pay[22] == 0:
            bad_pay[22] = 0x08
        self.assertEqual(dec.feed_bytes(bad_pay), [])
        self.assertEqual(dec.err_payload_crc, 1)

    def test_cobs_roundtrip_edge_patterns_and_zero_free_wire(self) -> None:
        dst_enc = bytearray(512)
        dst_dec = bytearray(512)
        patterns = [
            b"",
            b"\x00",
            b"\x00" * 300,
            b"\xFF" * 253,
            b"\xFF" * 254,
            b"\xFF" * 255,
            b"\xAA" * 256,
            bytes(i & 0xFF for i in range(300)),
        ]
        for pat in patterns:
            elen = cobs_encode_into(pat, len(pat), dst_enc)
            self.assertNotIn(0, dst_enc[:elen])
            dlen = cobs_decode_into(dst_enc, elen, dst_dec)
            self.assertEqual(bytes(dst_dec[:dlen]), pat)

        # Truncated COBS block must raise COBSError
        with self.assertRaises(COBSError):
            cobs_decode_into(b"\x05\x01\x02", 3, dst_dec)
        # Embedded 0x00 must raise COBSError
        with self.assertRaises(COBSError):
            cobs_decode_into(b"\x02\x00", 2, dst_dec)

    def test_replay_window_states_and_corrupt_seq_shield(self) -> None:
        rw = ReplayWindow(window_size=64)
        self.assertEqual(rw.commit(100), ReplayStatus.OK_IN_ORDER)
        self.assertEqual(rw.commit(105), ReplayStatus.OK_IN_ORDER)
        self.assertEqual(rw.commit(102), ReplayStatus.OK_OUT_OF_ORDER)
        self.assertEqual(rw.commit(102), ReplayStatus.ERR_REPLAY_DUPLICATE)
        self.assertEqual(rw.commit(105), ReplayStatus.ERR_REPLAY_DUPLICATE)
        self.assertEqual(rw.commit(42), ReplayStatus.OK_OUT_OF_ORDER)  # diff = 63 < 64
        self.assertEqual(rw.commit(41), ReplayStatus.ERR_REPLAY_TOO_OLD)  # diff = 64

        # Verify corrupted wire frame carrying huge forged seq_num=999999 does NOT poison max_seq
        enc = ZeroAllocEncoder(max_payload=64)
        dec = ZeroAllocDecoder(max_payload=64, window_size=64)
        dec.feed_bytes(enc.encode_bytes(1, 50, b"valid-50"))
        forged = bytearray(enc.encode_bytes(1, 999999, b"forged-payload"))
        forged[4] ^= 0x01
        if forged[4] == 0:
            forged[4] = 0x02
        self.assertEqual(dec.feed_bytes(forged), [])
        self.assertEqual(dec.replay.max_seq, 50)
        ok_51 = dec.feed_bytes(enc.encode_bytes(1, 51, b"valid-51"))
        self.assertEqual(len(ok_51), 1)
        self.assertEqual(ok_51[0].seq_num, 51)

    def test_burst_noise_overflow_and_zero_slip_resync(self) -> None:
        enc = ZeroAllocEncoder(max_payload=128)
        dec = ZeroAllocDecoder(max_payload=128, window_size=64)
        rng = random.Random(909)

        # 1. Inject truncated frame + runaway non-zero burst > max_cobs_len -> overflow recovery
        runaway = bytes(rng.randint(1, 255) for _ in range(dec.max_cobs_len + 40)) + b"\x00"
        self.assertEqual(dec.feed_bytes(runaway), [])
        self.assertEqual(dec.err_overflow, 1)

        # 2. Very next valid frame must decode immediately without frame slip
        res = dec.feed_bytes(enc.encode_bytes(2, 1, b"resynced-cleanly"))
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].payload, b"resynced-cleanly")

        # 3. Partial truncated frame without delimiter followed by 0x00 delimiter and clean frame #2
        partial = enc.encode_bytes(2, 2, b"partial-cut")[:-4]
        clean2 = b"\x00" + enc.encode_bytes(2, 3, b"frame-3-ok")
        res2 = dec.feed_bytes(partial + clean2)
        self.assertEqual(len(res2), 1)
        self.assertEqual(res2[0].seq_num, 3)

    def test_steady_state_zero_buffer_growth(self) -> None:
        enc = ZeroAllocEncoder(max_payload=256)
        seen_count = 0

        def cb(_v: int, _f: int, _mt: int, _seq: int, _ch: int, _pay: memoryview, _rs: ReplayStatus) -> None:
            nonlocal seen_count
            seen_count += 1

        dec = ZeroAllocDecoder(max_payload=256, window_size=64, on_frame=cb)
        cobs_id = id(dec._rx_cobs_buf)
        raw_id = id(dec._rx_raw_buf)
        cobs_cap = len(dec._rx_cobs_buf)
        raw_cap = len(dec._rx_raw_buf)
        payload = b"\x00\x01\x02\x03" * 20

        # Warm up once then measure steady-state memory & buffer identities
        dec.feed_bytes(enc.encode_bytes(1, 1, payload), collect=False)
        seen_count = 0
        tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()
        for seq in range(2, 1002):
            wire = enc.encode_into_internal(1, seq, payload)
            dec.feed_bytes(wire, collect=False)
        snap_after = tracemalloc.take_snapshot()
        tracemalloc.stop()

        self.assertEqual(seen_count, 1000)
        self.assertEqual(id(dec._rx_cobs_buf), cobs_id)
        self.assertEqual(id(dec._rx_raw_buf), raw_id)
        self.assertEqual(len(dec._rx_cobs_buf), cobs_cap)
        self.assertEqual(len(dec._rx_raw_buf), raw_cap)
        diff_bytes = sum(s.size_diff for s in snap_after.compare_to(snap_before, "lineno") if s.size_diff > 0)
        self.assertLess(diff_bytes, 4096)

    def test_benchmark_integrity_and_determinism(self) -> None:
        r1 = run_benchmark(seed=20261209, n_frames=2000)
        r2 = run_benchmark(seed=20261209, n_frames=2000)

        for m1, m2 in zip(r1["modes"], r2["modes"]):
            for field in (
                "valid_delivered",
                "corrupted_falsely_accepted",
                "replays_falsely_accepted",
                "post_burst_immediate_resync_pct",
                "header_crc_catches",
                "payload_crc_catches",
                "replay_catches",
                "fixed_ram_bytes",
            ):
                self.assertEqual(m1[field], m2[field])

        by_mode = {m["mode"]: m for m in r1["modes"]}
        prop = by_mode["cobs_dual_crc32c_replay"]
        naive = by_mode["naive_length_framed"]

        self.assertEqual(prop["corrupted_falsely_accepted"], 0)
        self.assertEqual(prop["replays_falsely_accepted"], 0)
        self.assertEqual(prop["post_burst_immediate_resync_pct"], 100.0)
        self.assertGreater(prop["valid_delivered_pct"], naive["valid_delivered_pct"])
        self.assertGreater(naive["replays_falsely_accepted"], 0)


if __name__ == "__main__":
    unittest.main()
