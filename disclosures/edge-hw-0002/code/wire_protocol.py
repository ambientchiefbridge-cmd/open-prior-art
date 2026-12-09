# Copyright 2026 ambientchiefbridge-cmd
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
"""Zero-Allocation COBS-Framed Telemetry and Command Wire Protocol with
Dual-CRC32C Header/Payload Integrity and Monotonic Replay Window.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import struct
from typing import Callable

# Castagnoli CRC32C reflected polynomial (0x82F63B78, RFC 3720 check == 0xE3069283)
_CRC32C_POLY = 0x82F63B78


def _build_crc32c_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ _CRC32C_POLY if (crc & 1) else (crc >> 1)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Compute Castagnoli CRC32C checksum over bytes-like input."""
    crc = init ^ 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


class COBSError(ValueError):
    """Raised when COBS encoding overflows or decoding detects invalid framing."""


class ReplayStatus(str, Enum):
    OK_IN_ORDER = "OK_IN_ORDER"
    OK_OUT_OF_ORDER = "OK_OUT_OF_ORDER"
    ERR_REPLAY_DUPLICATE = "ERR_REPLAY_DUPLICATE"
    ERR_REPLAY_TOO_OLD = "ERR_REPLAY_TOO_OLD"


# Raw header: version(B=1), flags(B=1), msg_type(H=2), seq_num(I=4),
#             payload_len(H=2), channel_id(H=2), header_crc32c(I=4) -> 16 bytes
HEADER_BODY_FMT = "<BBHIHH"
HEADER_BODY_SIZE = struct.calcsize(HEADER_BODY_FMT)  # 12 bytes
HEADER_CRC_OFFSET = 12
HEADER_SIZE = 16
TRAILER_SIZE = 4  # payload_crc32c (<I)
MIN_RAW_FRAME_SIZE = HEADER_SIZE + TRAILER_SIZE  # 20 bytes
PROTOCOL_VERSION = 1


def cobs_max_encoded_len(raw_len: int) -> int:
    return 1 if raw_len == 0 else raw_len + (raw_len // 254) + 1


def cobs_encode_into(
    src: bytes | bytearray | memoryview,
    src_len: int,
    dst: bytearray | memoryview,
) -> int:
    """Zero-allocation Consistent Overhead Byte Stuffing into preallocated dst."""
    if src_len < 0 or src_len > len(src):
        raise COBSError("Invalid src_len for COBS encode")
    max_needed = cobs_max_encoded_len(src_len)
    if len(dst) < max_needed:
        raise COBSError("Destination buffer too small for COBS encode")
    if src_len == 0:
        dst[0] = 1
        return 1

    read_idx = 0
    write_idx = 1
    code_idx = 0
    code = 1

    while read_idx < src_len:
        byte = src[read_idx]
        read_idx += 1
        if byte == 0:
            dst[code_idx] = code
            code_idx = write_idx
            write_idx += 1
            code = 1
        else:
            dst[write_idx] = byte
            write_idx += 1
            code += 1
            if code == 0xFF:
                dst[code_idx] = code
                code_idx = write_idx
                write_idx += 1
                code = 1

    dst[code_idx] = code
    return write_idx


def cobs_decode_into(
    src: bytes | bytearray | memoryview,
    src_len: int,
    dst: bytearray | memoryview,
) -> int:
    """Zero-allocation COBS decode into preallocated dst."""
    if src_len <= 0 or src_len > len(src):
        raise COBSError("Empty or invalid COBS frame length")
    read_idx = 0
    write_idx = 0
    dst_cap = len(dst)

    while read_idx < src_len:
        code = src[read_idx]
        if code == 0:
            raise COBSError("Unexpected 0x00 byte inside COBS payload")
        read_idx += 1
        copy_len = code - 1
        if read_idx + copy_len > src_len:
            raise COBSError("Truncated COBS block")
        if write_idx + copy_len > dst_cap:
            raise COBSError("Decoded payload exceeds destination buffer")
        for _ in range(copy_len):
            b = src[read_idx]
            if b == 0:
                raise COBSError("Unexpected 0x00 inside COBS data run")
            dst[write_idx] = b
            read_idx += 1
            write_idx += 1
        if code < 0xFF and read_idx < src_len:
            if write_idx >= dst_cap:
                raise COBSError("Destination overflow inserting implicit zero")
            dst[write_idx] = 0
            write_idx += 1

    return write_idx


class ReplayWindow:
    """Fixed-RAM monotonic 64-bit sliding bitmap replay window."""

    def __init__(self, window_size: int = 64) -> None:
        if window_size < 1 or window_size > 128:
            raise ValueError("window_size must be in [1, 128]")
        self.window_size = window_size
        self._mask = (1 << window_size) - 1
        self.initialized = False
        self.max_seq = 0
        self.bitmap = 0

    def reset(self) -> None:
        self.initialized = False
        self.max_seq = 0
        self.bitmap = 0

    def check(self, seq: int) -> ReplayStatus:
        """Read-only sequence check (never mutates window before CRC authentication)."""
        if not self.initialized or seq > self.max_seq:
            return ReplayStatus.OK_IN_ORDER
        diff = self.max_seq - seq
        if diff >= self.window_size:
            return ReplayStatus.ERR_REPLAY_TOO_OLD
        if (self.bitmap >> diff) & 1:
            return ReplayStatus.ERR_REPLAY_DUPLICATE
        return ReplayStatus.OK_OUT_OF_ORDER

    def commit(self, seq: int) -> ReplayStatus:
        """Commit authenticated sequence number into sliding bitmap."""
        status = self.check(seq)
        if status in (ReplayStatus.ERR_REPLAY_DUPLICATE, ReplayStatus.ERR_REPLAY_TOO_OLD):
            return status
        if not self.initialized:
            self.initialized = True
            self.max_seq = seq
            self.bitmap = 1
            return ReplayStatus.OK_IN_ORDER
        if seq > self.max_seq:
            shift = seq - self.max_seq
            if shift >= self.window_size:
                self.bitmap = 1
            else:
                self.bitmap = ((self.bitmap << shift) | 1) & self._mask
            self.max_seq = seq
            return ReplayStatus.OK_IN_ORDER
        diff = self.max_seq - seq
        self.bitmap |= 1 << diff
        return ReplayStatus.OK_OUT_OF_ORDER


@dataclass(frozen=True)
class DecodedFrame:
    version: int
    flags: int
    msg_type: int
    seq_num: int
    channel_id: int
    payload: bytes
    replay_status: ReplayStatus


class ZeroAllocEncoder:
    """Fixed-buffer COBS + Dual-CRC32C wire frame encoder."""

    def __init__(self, max_payload: int = 256) -> None:
        if max_payload < 1 or max_payload > 65535:
            raise ValueError("max_payload must be in [1, 65535]")
        self.max_payload = max_payload
        self.max_raw_len = HEADER_SIZE + max_payload + TRAILER_SIZE
        # Leading 0x00 flushes arbitrary line noise + COBS frame + trailing 0x00 terminator
        self.max_wire_len = 1 + cobs_max_encoded_len(self.max_raw_len) + 1
        self._raw_buf = bytearray(self.max_raw_len)
        self._wire_buf = bytearray(self.max_wire_len)
        self._raw_mv = memoryview(self._raw_buf)
        self._wire_mv = memoryview(self._wire_buf)
        self._wire_payload_mv = self._wire_mv[1:]

    def fixed_ram_bytes(self) -> int:
        return len(self._raw_buf) + len(self._wire_buf)

    def encode_into_internal(
        self,
        msg_type: int,
        seq_num: int,
        payload: bytes | bytearray | memoryview,
        flags: int = 0,
        channel_id: int = 0,
    ) -> memoryview:
        """Encode frame directly into internal fixed wire buffer and return slice view."""
        plen = len(payload)
        if plen > self.max_payload:
            raise ValueError(f"Payload length {plen} exceeds max_payload {self.max_payload}")
        struct.pack_into(
            HEADER_BODY_FMT,
            self._raw_buf,
            0,
            PROTOCOL_VERSION,
            flags & 0xFF,
            msg_type & 0xFFFF,
            seq_num & 0xFFFFFFFF,
            plen,
            channel_id & 0xFFFF,
        )
        hdr_crc = crc32c(self._raw_mv[:HEADER_BODY_SIZE])
        struct.pack_into("<I", self._raw_buf, HEADER_CRC_OFFSET, hdr_crc)

        if plen > 0:
            self._raw_buf[HEADER_SIZE : HEADER_SIZE + plen] = payload

        # Payload CRC32C covers header_body (bytes 0..11) + payload for splice protection
        pcrc_init = crc32c(self._raw_mv[:HEADER_BODY_SIZE])
        pay_crc = crc32c(self._raw_mv[HEADER_SIZE : HEADER_SIZE + plen], init=pcrc_init)
        raw_len = HEADER_SIZE + plen + TRAILER_SIZE
        struct.pack_into("<I", self._raw_buf, HEADER_SIZE + plen, pay_crc)

        self._wire_buf[0] = 0x00
        cobs_len = cobs_encode_into(self._raw_mv, raw_len, self._wire_payload_mv)
        self._wire_buf[1 + cobs_len] = 0x00
        return self._wire_mv[: 2 + cobs_len]

    def encode_bytes(
        self,
        msg_type: int,
        seq_num: int,
        payload: bytes | bytearray | memoryview,
        flags: int = 0,
        channel_id: int = 0,
    ) -> bytes:
        return bytes(self.encode_into_internal(msg_type, seq_num, payload, flags=flags, channel_id=channel_id))


class ZeroAllocDecoder:
    """Streaming fixed-RAM COBS + Dual-CRC32C + Replay-Window decoder."""

    def __init__(
        self,
        max_payload: int = 256,
        window_size: int = 64,
        on_frame: Callable[[int, int, int, int, int, memoryview, ReplayStatus], None] | None = None,
    ) -> None:
        self.max_payload = max_payload
        self.max_raw_len = HEADER_SIZE + max_payload + TRAILER_SIZE
        self.max_cobs_len = cobs_max_encoded_len(self.max_raw_len)
        self._rx_cobs_buf = bytearray(self.max_cobs_len)
        self._rx_raw_buf = bytearray(self.max_raw_len)
        self._cobs_mv = memoryview(self._rx_cobs_buf)
        self._raw_mv = memoryview(self._rx_raw_buf)
        self._rx_len = 0
        self._in_overflow = False
        self.replay = ReplayWindow(window_size=window_size)
        self.on_frame = on_frame

        # Diagnostic counters
        self.frames_accepted = 0
        self.err_cobs = 0
        self.err_length = 0
        self.err_version = 0
        self.err_header_crc = 0
        self.err_payload_crc = 0
        self.err_replay_dup = 0
        self.err_replay_old = 0
        self.err_overflow = 0

    def fixed_ram_bytes(self) -> int:
        # 2 scratch buffers + 16 bytes for replay/counters state
        return len(self._rx_cobs_buf) + len(self._rx_raw_buf) + 16

    def _process_frame(self, collected: list[DecodedFrame] | None) -> None:
        try:
            raw_len = cobs_decode_into(self._cobs_mv, self._rx_len, self._raw_mv)
        except COBSError:
            self.err_cobs += 1
            return

        if raw_len < MIN_RAW_FRAME_SIZE:
            self.err_length += 1
            return

        ver, flags, msg_type, seq_num, plen, chan_id = struct.unpack_from(HEADER_BODY_FMT, self._rx_raw_buf, 0)
        if ver != PROTOCOL_VERSION:
            self.err_version += 1
            return

        (rx_hdr_crc,) = struct.unpack_from("<I", self._rx_raw_buf, HEADER_CRC_OFFSET)
        calc_hdr_crc = crc32c(self._raw_mv[:HEADER_BODY_SIZE])
        if rx_hdr_crc != calc_hdr_crc:
            self.err_header_crc += 1
            return

        if plen > self.max_payload or raw_len != (HEADER_SIZE + plen + TRAILER_SIZE):
            self.err_length += 1
            return

        (rx_pay_crc,) = struct.unpack_from("<I", self._rx_raw_buf, HEADER_SIZE + plen)
        pcrc_init = crc32c(self._raw_mv[:HEADER_BODY_SIZE])
        calc_pay_crc = crc32c(self._raw_mv[HEADER_SIZE : HEADER_SIZE + plen], init=pcrc_init)
        if rx_pay_crc != calc_pay_crc:
            self.err_payload_crc += 1
            return

        r_status = self.replay.check(seq_num)
        if r_status == ReplayStatus.ERR_REPLAY_DUPLICATE:
            self.err_replay_dup += 1
            return
        if r_status == ReplayStatus.ERR_REPLAY_TOO_OLD:
            self.err_replay_old += 1
            return

        committed_status = self.replay.commit(seq_num)
        self.frames_accepted += 1
        payload_view = self._raw_mv[HEADER_SIZE : HEADER_SIZE + plen]
        if self.on_frame is not None:
            self.on_frame(ver, flags, msg_type, seq_num, chan_id, payload_view, committed_status)
        if collected is not None:
            collected.append(
                DecodedFrame(
                    version=ver,
                    flags=flags,
                    msg_type=msg_type,
                    seq_num=seq_num,
                    channel_id=chan_id,
                    payload=bytes(payload_view),
                    replay_status=committed_status,
                )
            )

    def feed_bytes(self, chunk: bytes | bytearray | memoryview, collect: bool = True) -> list[DecodedFrame]:
        """Process incoming wire stream bytes with zero dynamic framing allocations."""
        out: list[DecodedFrame] | None = [] if collect else None
        cobs_buf = self._rx_cobs_buf
        max_len = self.max_cobs_len

        for b in chunk:
            if b == 0:
                if self._in_overflow:
                    self._in_overflow = False
                    self._rx_len = 0
                elif self._rx_len > 0:
                    self._process_frame(out)
                    self._rx_len = 0
            else:
                if self._in_overflow:
                    continue
                if self._rx_len >= max_len:
                    self.err_overflow += 1
                    self._in_overflow = True
                    self._rx_len = 0
                else:
                    cobs_buf[self._rx_len] = b
                    self._rx_len += 1
        return out if out is not None else []


def _crc16_ccitt(data: bytes | bytearray) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


class NaiveLengthFramedProtocol:
    """Baseline length-prefixed serial protocol with single CRC16 and no replay window."""

    SYNC0 = 0xAA
    SYNC1 = 0x55

    def __init__(self, max_payload: int = 256) -> None:
        self.max_payload = max_payload
        self._state = 0  # 0=sync0, 1=sync1, 2=len_hi, 3=len_lo, 4=body+crc
        self._len_hi = 0
        self._expected_body = 0
        self._buf = bytearray()
        self.frames_accepted = 0
        self.errors = 0

    def encode(self, seq_num: int, payload: bytes) -> bytes:
        plen = len(payload)
        body = struct.pack("<I", seq_num & 0xFFFFFFFF) + payload
        crc = _crc16_ccitt(struct.pack("<H", plen) + body)
        return bytes([self.SYNC0, self.SYNC1]) + struct.pack("<H", plen) + body + struct.pack("<H", crc)

    def feed_bytes(self, chunk: bytes | bytearray) -> list[tuple[int, bytes]]:
        out: list[tuple[int, bytes]] = []
        for b in chunk:
            if self._state == 0:
                if b == self.SYNC0:
                    self._state = 1
            elif self._state == 1:
                if b == self.SYNC1:
                    self._state = 2
                elif b != self.SYNC0:
                    self._state = 0
            elif self._state == 2:
                self._len_hi = b
                self._state = 3
            elif self._state == 3:
                plen = self._len_hi | (b << 8)
                if plen > self.max_payload:
                    self.errors += 1
                    self._state = 0
                else:
                    self._expected_body = 4 + plen + 2
                    self._buf.clear()
                    self._state = 4
            else:
                self._buf.append(b)
                if len(self._buf) == self._expected_body:
                    plen = self._expected_body - 6
                    crc_in = struct.unpack_from("<H", self._buf, 4 + plen)[0]
                    calc = _crc16_ccitt(struct.pack("<H", plen) + bytes(self._buf[: 4 + plen]))
                    if crc_in == calc:
                        seq = struct.unpack_from("<I", self._buf, 0)[0]
                        self.frames_accepted += 1
                        out.append((seq, bytes(self._buf[4 : 4 + plen])))
                    else:
                        self.errors += 1
                    self._state = 0
        return out
