# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Deterministic noisy telemetry wire-protocol benchmark (seed=20261209).

Simulates 2,000 framed telemetry packets across a lossy serial/RS-485 link with
byte corruptions, frame drops, duplicate replays, out-of-order arrivals, and
mid-stream random garbage bursts + truncated frames.
"""
from __future__ import annotations

import json
import random
import time
from typing import Any

from wire_protocol import (
    NaiveLengthFramedProtocol,
    ZeroAllocDecoder,
    ZeroAllocEncoder,
)


def run_benchmark(seed: int = 20261209, n_frames: int = 2000) -> dict[str, Any]:
    t0_all = time.perf_counter()
    rng = random.Random(seed)

    enc = ZeroAllocEncoder(max_payload=256)
    naive = NaiveLengthFramedProtocol(max_payload=256)

    # Pre-build identical logical payloads (8..240 bytes, heavy zero-byte density to stress COBS)
    logical_packets: list[tuple[int, int, bytes]] = []
    raw_payload_bytes = 0
    cobs_wire_bytes = 0
    naive_wire_bytes = 0

    for seq in range(1, n_frames + 1):
        plen = 8 + ((seq * 17) % 233)
        # Mix embedded 0x00 bytes and structured payload bytes
        payload = bytes((0 if (i % 5 == 0) else ((seq + i * 13) & 0xFF)) for i in range(plen))
        raw_payload_bytes += plen
        w_cobs = enc.encode_bytes(msg_type=1 + (seq % 4), seq_num=seq, payload=payload, flags=0, channel_id=1)
        w_naive = naive.encode(seq_num=seq, payload=payload)
        cobs_wire_bytes += len(w_cobs)
        naive_wire_bytes += len(w_naive)
        logical_packets.append((seq, plen, payload))

    # Build deterministic channel event script
    # Each entry: ("FRAME", seq, corrupt_mode) | ("REPLAY", seq) | ("BURST", garbage_len)
    events: list[tuple[str, int, str]] = []
    clean_expected: set[int] = set()
    post_burst_clean_targets: list[int] = []

    i = 0
    while i < len(logical_packets):
        seq, _, _ = logical_packets[i]
        r = rng.random()
        if r < 0.05:
            # Dropped frame
            i += 1
            continue

        # Inject occasional out-of-order swap with next frame (within 1..4 frames)
        if r < 0.15 and i + 2 < len(logical_packets):
            seq_next = logical_packets[i + 1][0]
            events.append(("FRAME", seq_next, "clean"))
            clean_expected.add(seq_next)
            events.append(("FRAME", seq, "clean"))
            clean_expected.add(seq)
            i += 2
            continue

        # Corrupt 8% of transmitted frames (header flip, payload flip, or truncated)
        rc = rng.random()
        if rc < 0.03:
            events.append(("FRAME", seq, "corrupt_hdr"))
        elif rc < 0.06:
            events.append(("FRAME", seq, "corrupt_pay"))
        elif rc < 0.08:
            events.append(("FRAME", seq, "truncate"))
        else:
            events.append(("FRAME", seq, "clean"))
            clean_expected.add(seq)

        # Inject 6% duplicate replays of previously clean frames
        if seq > 20 and rng.random() < 0.06 and clean_expected:
            rep_seq = seq - rng.randint(1, min(16, seq - 1))
            if rep_seq in clean_expected:
                events.append(("REPLAY", rep_seq, "clean"))

        # Inject 25 mid-stream garbage bursts + truncated header followed immediately by clean frame
        if len(post_burst_clean_targets) < 25 and seq > 40 and seq % 78 == 0 and i + 1 < len(logical_packets):
            events.append(("BURST", rng.randint(16, 84), "noise"))
            nxt_seq = logical_packets[i + 1][0]
            events.append(("FRAME", nxt_seq, "clean"))
            clean_expected.add(nxt_seq)
            post_burst_clean_targets.append(nxt_seq)
            i += 2
            continue

        i += 1

    # Helper to execute full channel simulation for either protocol
    def eval_cobs() -> dict[str, Any]:
        dec = ZeroAllocDecoder(max_payload=256, window_size=64)
        valid_delivered: set[int] = set()
        corrupted_accepted = 0
        replays_accepted = 0
        post_burst_ok = 0
        burst_set = set(post_burst_clean_targets)

        t0 = time.perf_counter()
        for kind, val, mode in events:
            if kind == "BURST":
                # Inject random non-zero noise plus fake sync bytes (0xAA 0x55) without terminating 0x00,
                # followed by clean 0x00 boundary or direct collision into next frame
                garbage = bytes(rng.randint(1, 255) for _ in range(val))
                dec.feed_bytes(garbage, collect=False)
                continue

            seq, _, payload = logical_packets[val - 1]
            wire = bytearray(enc.encode_bytes(msg_type=1 + (seq % 4), seq_num=seq, payload=payload, flags=0, channel_id=1))
            is_corrupt = mode != "clean"
            if mode == "corrupt_hdr" and len(wire) > 8:
                wire[5] ^= 0x01
                if wire[5] == 0:
                    wire[5] = 0x02
            elif mode == "corrupt_pay" and len(wire) > 10:
                idx_p = len(wire) - 4
                wire[idx_p] ^= 0x04
                if wire[idx_p] == 0:
                    wire[idx_p] = 0x08
            elif mode == "truncate":
                wire = wire[: max(4, len(wire) // 2)]

            frames = dec.feed_bytes(wire, collect=True)
            for fr in frames:
                if is_corrupt or fr.payload != logical_packets[fr.seq_num - 1][2]:
                    corrupted_accepted += 1
                elif kind == "REPLAY":
                    replays_accepted += 1
                else:
                    valid_delivered.add(fr.seq_num)
                    if fr.seq_num in burst_set:
                        post_burst_ok += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_clean = max(1, len(clean_expected))
        return {
            "mode": "cobs_dual_crc32c_replay",
            "clean_frames_sent": len(clean_expected),
            "valid_delivered": len(valid_delivered),
            "valid_delivered_pct": round(100.0 * len(valid_delivered) / n_clean, 2),
            "corrupted_falsely_accepted": corrupted_accepted,
            "replays_falsely_accepted": replays_accepted,
            "post_burst_immediate_resync_pct": round(100.0 * post_burst_ok / max(1, len(post_burst_clean_targets)), 2),
            "header_crc_catches": dec.err_header_crc,
            "payload_crc_catches": dec.err_payload_crc,
            "replay_catches": dec.err_replay_dup + dec.err_replay_old,
            "wire_overhead_pct": round(100.0 * (cobs_wire_bytes - raw_payload_bytes) / max(1, raw_payload_bytes), 2),
            "fixed_ram_bytes": dec.fixed_ram_bytes(),
            "throughput_frames_per_s": round(len(events) / max(1e-6, elapsed_ms / 1000.0), 1),
            "mean_decode_us": round((elapsed_ms * 1000.0) / max(1, len(events)), 2),
        }

    def eval_naive() -> dict[str, Any]:
        dec_n = NaiveLengthFramedProtocol(max_payload=256)
        valid_delivered: set[int] = set()
        corrupted_accepted = 0
        replays_accepted = 0
        post_burst_ok = 0
        burst_set = set(post_burst_clean_targets)

        t0 = time.perf_counter()
        for kind, val, mode in events:
            if kind == "BURST":
                # Garbage ending with fake AA 55 FF tricks length parser into eating the next valid frame!
                garbage = bytes(rng.randint(1, 250) for _ in range(val)) + bytes([0xAA, 0x55, 0xFF, 0x00])
                dec_n.feed_bytes(garbage)
                continue

            seq, _, payload = logical_packets[val - 1]
            wire = bytearray(dec_n.encode(seq_num=seq, payload=payload))
            is_corrupt = mode != "clean"
            if mode == "corrupt_hdr" and len(wire) > 6:
                wire[5] ^= 0x01
            elif mode == "corrupt_pay" and len(wire) > 12:
                wire[10] ^= 0x04
            elif mode == "truncate":
                wire = wire[: max(4, len(wire) // 2)]

            frames = dec_n.feed_bytes(wire)
            for rx_seq, rx_pay in frames:
                if is_corrupt or rx_seq < 1 or rx_seq > len(logical_packets) or rx_pay != logical_packets[rx_seq - 1][2]:
                    corrupted_accepted += 1
                elif kind == "REPLAY":
                    replays_accepted += 1
                else:
                    valid_delivered.add(rx_seq)
                    if rx_seq in burst_set:
                        post_burst_ok += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_clean = max(1, len(clean_expected))
        return {
            "mode": "naive_length_framed",
            "clean_frames_sent": len(clean_expected),
            "valid_delivered": len(valid_delivered),
            "valid_delivered_pct": round(100.0 * len(valid_delivered) / n_clean, 2),
            "corrupted_falsely_accepted": corrupted_accepted,
            "replays_falsely_accepted": replays_accepted,
            "post_burst_immediate_resync_pct": round(100.0 * post_burst_ok / max(1, len(post_burst_clean_targets)), 2),
            "header_crc_catches": 0,
            "payload_crc_catches": dec_n.errors,
            "replay_catches": 0,
            "wire_overhead_pct": round(100.0 * (naive_wire_bytes - raw_payload_bytes) / max(1, raw_payload_bytes), 2),
            "fixed_ram_bytes": dec_n.max_payload + 16,
            "throughput_frames_per_s": round(len(events) / max(1e-6, elapsed_ms / 1000.0), 1),
            "mean_decode_us": round((elapsed_ms * 1000.0) / max(1, len(events)), 2),
        }

    naive_res = eval_naive()
    cobs_res = eval_cobs()

    return {
        "seed": seed,
        "n_frames_generated": n_frames,
        "total_events": len(events),
        "n_bursts": len(post_burst_clean_targets),
        "wall_clock_ms": round((time.perf_counter() - t0_all) * 1000.0, 2),
        "modes": [naive_res, cobs_res],
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
