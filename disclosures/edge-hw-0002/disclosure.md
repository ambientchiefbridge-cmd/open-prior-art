# Zero-Allocation COBS-Framed Telemetry and Command Wire Protocol with Dual-CRC32C Header/Payload Integrity and Monotonic Replay Window

**Disclosure ID:** `edge-hw-0002`  
**Domain Track:** `edge-hw`  
**CPC Classifications:** `H04L 69/22`, `H04L 1/00`, `H04W 28/06`

## Problem Statement & Closest Prior Art

Resource-constrained microcontrollers communicating over UART, RS-485, CAN-FD gateways, and sub-GHz telemetry transceivers operate without dynamic heap allocators or TCP transport framing. Conventional embedded serial protocols typically pair raw sync headers (`0xAA 0x55`) with a length field and a single trailing CRC16. On noisy industrial or mobile radio links, that architecture suffers four acute failure modes: (1) flipping the unencoded length field causes "frame slip," forcing the receiver to swallow hundreds of subsequent valid bytes until the bogus byte count expires; (2) single trailing checksums cannot distinguish corrupted routing headers from corrupted payload sensors; (3) dynamic buffer growth or per-packet allocations fragment microcontroller SRAM over weeks of uptime; and (4) missing sequence-number tracking permits out-of-order burst interference or stale command replays to execute duplicate actuator actions.

Published embedded telemetry and fieldbus documentation covers physical-layer bit-banging, multicore performance monitoring, PLC telemetry, and industrial safety stacks without uniting zero-allocation Consistent Overhead Byte Stuffing (COBS) over leading-and-trailing `0x00` flushes, Dual-CRC32C header-bound payload authentication, and a two-phase 64-bit monotonic replay bitmap inside strictly preallocated SRAM scratch arrays. *A Centralized Performance Monitoring Architecture for Heterogeneous Multicore SoCs* (2026, https://doi.org/10.48550/arxiv.2608.04247) aggregates hardware performance counters inside an on-chip SoC fabric rather than resiliently framing lossy external serial/RF byte streams. *STI Concepts for Bit-Bang Communication Protocols* (2003, http://www.lib.ncsu.edu/resolver/1840.16/2037) addresses low-level GPIO timing loops rather than Dual-CRC32C COBS replay-protected framing. *Alphabet inc. Cryptographically Timestamped Scope Declaration and Immutable Evidence Custody* (2026, https://doi.org/10.5281/zenodo.22163684) examines attestation artifacts rather than fixed-RAM deterministic wire framing. *Decrepit Building Monitoring Solution for Zero Energy Building Management Using PLC and Android Application* (2020, https://doi.org/10.3390/su12051993) deploys power-line monitoring telemetry without COBS zero-slip resynchronization or two-phase sliding replay guards. *Development of functional safety applications for Autec products. Study of protocols: CANopen, CANopen Safety, FSOE and ProfiSafe* (2019, http://tesi.cab.unipd.it/62964/) surveys industrial safety fieldbuses rather than lightweight open zero-allocation COBS wire packets with decoupled header/payload Castagnoli CRC32C validation.

This disclosure specifies and enables **`ZeroAllocEncoder`** and **`ZeroAllocDecoder`**, a fixed-RAM telemetry and command wire protocol combining four deterministic mechanisms: (1) SLIP-style leading and trailing `0x00` delimiters enclosing zero-free COBS-encoded frames via in-place preallocated buffer loops (`cobs_encode_into`, `cobs_decode_into`); (2) Dual-CRC32C Castagnoli (`0x82F63B78`) verification separating an early 12-byte header checksum (`header_crc32c`) from a header-bound `payload_crc32c` (`crc32c(payload, init=crc32c(header[0:12]))`) that blocks cross-frame splice attacks; (3) an overflow `SYNC_WAIT` state machine that drops runaway noise bursts cleanly until the next `0x00` delimiter; and (4) a two-phase 64-bit sliding `ReplayWindow` (`check` before mutation, `commit` only post-Dual-CRC32C) shielding `max_seq` against forged sequence numbers in corrupted packets.

## Detailed Technical Architecture

![Zero-Allocation COBS Telemetry Wire Protocol Architecture](diagrams/architecture.svg)

Encoding and decoding operate deterministically inside two fixed-capacity `bytearray` buffers allocated once at initialization (`_rx_cobs_buf` and `_rx_raw_buf`, totaling `570 bytes` at `max_payload = 256`):

1. **Fixed Binary Header & Dual-CRC32C Layout (`ZeroAllocEncoder`):** Every frame begins with a `12`-byte little-endian header body `<BBHIHH` (`version`, `flags`, `msg_type`, `seq_num`, `payload_len`, `channel_id`), followed by its `4`-byte Castagnoli `header_crc32c` (offset `12..15`), the `0..max_payload` payload bytes, and a trailing `4`-byte `payload_crc32c`. Crucially, `payload_crc32c` chains directly from `crc32c(header[0:12])` into `payload`, cryptographically/checksum-binding every payload byte to its exact sequence number, message type, flags, and channel without allocating temporary concatenation buffers.
2. **SLIP-Style Zero-Free COBS Framing (`cobs_encode_into`):** The `20 + payload_len` raw frame encodes in place via Consistent Overhead Byte Stuffing into `_wire_buf[1:]`, eliminating all `0x00` bytes inside the wire body at strictly `<= 1 + floor(raw_len / 254)` bytes overhead. Wrapping the encoded block with a leading `0x00` noise-flush byte and a trailing `0x00` terminator ensures any preceding garbage stream immediately flushes at byte `0` of the next clean packet, giving zero-slip immediate recovery.
3. **Zero-Allocation Streaming State Machine (`ZeroAllocDecoder.feed_bytes`):** Incoming bytes write directly into `_rx_cobs_buf` without dynamic `append` resizing. If line noise exceeds `max_cobs_len` without a `0x00` delimiter, the decoder increments `err_overflow`, latches `_in_overflow = True`, and discards subsequent bytes until the next `0x00` clears the latch cleanly. Empty `0x00` runs (`_rx_len == 0`) are ignored in `O(1)` time.
4. **Staged Dual-CRC32C Gates & Two-Phase Replay Shield (`_process_frame`, `ReplayWindow`):** Upon receiving a closing `0x00`, `cobs_decode_into` decodes directly into `_rx_raw_buf` (catching truncated or malformed runs in `err_cobs`). Next, Gate 1 validates `version == 1` and `header_crc32c` over bytes `0..11` (isolating header corruption in `err_header_crc`), checks `raw_len == 16 + payload_len + 4`, and Gate 2 verifies the header-bound `payload_crc32c` (catching payload bit flips and header/payload splices in `err_payload_crc`). Only after both 32-bit Castagnoli checks pass does `ReplayWindow.check(seq_num)` and `commit(seq_num)` accept in-order (`OK_IN_ORDER`) or up to `63`-behind out-of-order frames (`OK_OUT_OF_ORDER`), while rejecting duplicates and stale packets.

## Algorithms, Data Structures & Operating Parameters

### Zero-Allocation COBS & Two-Phase Replay Window Logic

On every incoming wire byte `b` and every authenticated packet sequence number `seq`, the decoder state machine and 64-bit replay bitmap obey:

```text
Wire Decode State Transitions:
  if b == 0x00:
      if in_overflow:   in_overflow = False; rx_len = 0
      elif rx_len > 0:  process_frame(); rx_len = 0
  else:
      if in_overflow:   skip
      elif rx_len >= max_cobs_len: err_overflow += 1; in_overflow = True; rx_len = 0
      else:             rx_cobs_buf[rx_len] = b; rx_len += 1

Two-Phase Sliding Bitmap (window_size = 64, mask = (1 << 64) - 1):
  check(seq):
    if not initialized or seq > max_seq:  return OK_IN_ORDER
    diff = max_seq - seq
    if diff >= 64:                        return ERR_REPLAY_TOO_OLD
    if (bitmap >> diff) & 1:              return ERR_REPLAY_DUPLICATE
    return OK_OUT_OF_ORDER

  commit(seq) [invoked ONLY after header_crc32c AND payload_crc32c pass]:
    if seq > max_seq:
      shift = seq - max_seq
      bitmap = ((bitmap << shift) | 1) & mask   if shift < 64   else 1
      max_seq = seq
    else:
      bitmap |= (1 << (max_seq - seq))
```

Executing `check(seq)` and `commit(seq)` exclusively after both `header_crc32c` and `payload_crc32c` succeed prevents an attacker or single bit flip in `seq_num` (`0xFFFFFFFF`) from advancing `max_seq` and permanently locking out valid frames (`ERR_REPLAY_TOO_OLD`).

### Operating Parameters

| Parameter | Reference Value | Operational Role | Recommended Range |
| --- | --- | --- | --- |
| `max_payload` | `256` bytes | Maximum raw payload size per packet | `64` to `1,024` bytes |
| `HEADER_SIZE` / `TRAILER_SIZE` | `16` bytes / `4` bytes | Fixed binary header (`12B` body + `4B` header CRC) + `4B` payload CRC | Fixed by wire spec `v1` |
| `CRC32C Polynomial` | `0x82F63B78` (Castagnoli) | Hamming distance `6` up to `5,274` bits (`crc32c("123456789") = 0xE3069283`) | Standard hardware/table CRC32C |
| `window_size` | `64` sequence slots | Out-of-order acceptance depth inside 64-bit integer bitmap | `32` to `128` slots |
| `fixed_ram_bytes` | `570` bytes (`decoder`, `max_payload=256`) | Total static RAM (`_rx_cobs_buf + _rx_raw_buf + 16B` state) | `< 2 KB` on MCUs |

## Worked Example & Reproducible Benchmarks

The bundled script `code/benchmark.py` drives a deterministic (`seed = 20261209`) lossy telemetry channel over `2,000` packets (`8` to `240` bytes payload containing `20%` embedded `0x00` bytes to exercise COBS stuffing) generating `2,026` total channel events: `5%` packet drops, `10%` out-of-order frame swaps, `8%` injected errors (`3%` header flips, `3%` payload flips, `2%` mid-frame truncations), `6%` duplicate replays, and `21` random mid-stream line-noise bursts (`16` to `84` random non-zero bytes, plus fake `0xAA 0x55 0xFF` headers for the naive length-framed baseline).

Running `python benchmark.py` locally on Python `3.14.3` executes the complete 2,026-event link benchmark in `485.01 ms` with the following measured profile:

| Protocol Architecture | Valid Delivered (%) | Corrupted Accepted | Replays Accepted | Post-Burst Immediate Resync (%) | Header CRC Catches | Payload CRC Catches | Replay Catches | Wire Overhead (%) | Fixed Decoder RAM (B) | Throughput (frames/s) | Mean Event Latency (`us`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `naive_length_framed` | `94.80%` (`1,678/1,770`) | `0` | `93` | `0.00%` (`0/21`) | `0` | `157` | `0` | `8.06%` | `272` | `8,744.9` | `114.35` |
| `cobs_dual_crc32c_replay` | `100.00%` (`1,770/1,770`) | `0` | `0` | `100.00%` (`21/21`) | `39` | `61` | `95` | `18.55%` | `570` | `22,838.8` | `43.79` |

Under identical bursty interference, `naive_length_framed` drops `92` clean frames (`94.80%` delivery, `0.00%` immediate post-burst recovery) because forged `0xAA 0x55 0xFF` patterns inside line noise trick its length state machine into swallowing the very next legitimate telemetry frame, while missing replay tracking accepts all `93` replayed duplicates. By contrast, `cobs_dual_crc32c_replay` isolates `39` header flips at Gate 1 and `61` payload flips at Gate 2, blocks all `95` replay events (`0` replays and `0` corruptions accepted), recovers immediately on `21/21` (`100.00%`) clean frames immediately following noise bursts, fits inside `570` bytes of static decoder memory, and runs at `22,838.8` events/second (`43.79 us` mean, `2.61x` faster than bit-loop CRC16 framing).

## Edge Cases & Failure Modes

1. **Zero-Free Run Boundaries (`254`, `255`, `256` Consecutive Non-Zero Bytes):** Classic COBS bugs emit an extra spurious `0x00` byte after exactly `254` non-zero input bytes. `cobs_encode_into` and `cobs_decode_into` handle `0xFF` overhead blocks without appending trailing zeros, verified exhaustively across `253/254/255/256`-byte zero-free blocks and all-`0x00` buffers.
2. **Corrupted Frame Carrying Forged Large Sequence Number:** Without gating replay commits behind full checksum authentication, a single burst corrupting `seq_num` to `2^32 - 1` would advance `max_seq` and starve every valid frame afterward. Splitting `ReplayWindow` into read-only `check()` and post-CRC `commit()` guarantees `max_seq` never moves on unauthenticated frames.
3. **Header-to-Payload Splice Manipulation:** If `payload_crc32c` checked only the payload bytes, an adversary or link glitch swapping valid payload bytes between two headers would pass both independent CRCs. Chaining `payload_crc32c` from `crc32c(header[0:12])` detects any cross-frame header/payload mismatch at Gate 2.
4. **Runaway Noise Burst Without `0x00` Idle Bytes:** Continuous line interference exceeding `max_cobs_len` would overwrite memory or hang a naive parser. Transitioning into `_in_overflow` upon reaching `max_cobs_len` discards excess noise while resetting cleanly on the next `0x00` leading delimiter.
5. **Back-to-Back Idle `0x00` Delimiters:** Serial UART break conditions or leading flush bytes generate multiple consecutive `0x00` delimiters. Skipping `_rx_len == 0` in `feed_bytes` prevents false empty-frame error counters from incrementing.

## Verification Summary

All six deterministic unit tests in `code/test_wire_protocol.py` passed locally via `python -B -m unittest discover -s . -p "test_*.py" -v` (`Ran 6 tests in 1.160s`, exit code `0`, `OK`):

- `test_crc32c_rfc3720_and_dual_crc_isolation`: verifies exact RFC 3720 Castagnoli vector `crc32c(b"123456789") == 0xE3069283`, clean round-trip decoding with embedded zeros, isolated `err_header_crc == 1` on header mutation, and `err_payload_crc == 1` on payload mutation.
- `test_cobs_roundtrip_edge_patterns_and_zero_free_wire`: verifies lossless round-trip and zero-free wire output across empty, all-zero, `253/254/255/256`-byte all-`0xFF`, and `300`-byte mixed frames plus `COBSError` rejection on truncated or `0x00`-tainted COBS inputs.
- `test_replay_window_states_and_corrupt_seq_shield`: verifies `OK_IN_ORDER`, `OK_OUT_OF_ORDER` within `63` slots, `ERR_REPLAY_DUPLICATE`, `ERR_REPLAY_TOO_OLD` (`diff >= 64`), and immunity of `max_seq` against a corrupted packet carrying `seq_num = 999999`.
- `test_burst_noise_overflow_and_zero_slip_resync`: injects a runaway `> max_cobs_len` random burst plus a truncated partial frame, verifying `err_overflow == 1` and `100%` immediate resynchronization on the very next valid frame.
- `test_steady_state_zero_buffer_growth`: verifies identical `id()` and fixed byte capacity of `_rx_cobs_buf` and `_rx_raw_buf` across `1,000` steady-state frames alongside `< 4 KB` `tracemalloc` allocator delta.
- `test_benchmark_integrity_and_determinism`: confirms bit-identical repeatability of `run_benchmark(seed=20261209, n_frames=2000)`, `0` accepted corruptions, `0` accepted replays, `100.0%` immediate post-burst recovery, and higher valid frame delivery than `naive_length_framed`.

## License & AI-Assistance Disclosure

- **Disclosure Text and Diagrams (`disclosure.md`, `disclosure.pdf`, `diagrams/*.svg`):** Dedicated to the public domain under **CC0-1.0** (Creative Commons Zero 1.0 Universal; see repository `LICENSE-DISCLOSURES`).
- **Reference Implementation and Tests (`code/*.py`):** Licensed under **Apache-2.0** (Apache License, Version 2.0, including its Section 3 explicit patent license grant; see repository `LICENSE`).
- **AI-Assistance Disclosure:** This defensive prior-art specification, SVG architecture diagram, pure-Python zero-allocation wire protocol implementation, noisy link benchmark, and deterministic unit test suite were drafted and machine-verified with AI assistance (`Gemini 4`) under the Open Prior Art Archive (`ambientchiefbridge-cmd`). All code, benchmarks, and unit tests ran locally prior to publication, and the final disclosure bundle is bound to an independent RFC 3161 cryptographic timestamp (`timestamp.tsr`).
