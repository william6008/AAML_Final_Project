#!/usr/bin/env python3
"""Emit exact binary32 conversion and quantization vectors."""
import math
import random
import struct


def words(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def number(x):
    return struct.unpack('<f', struct.pack('<I', x))[0]


def key(word):
    return word ^ (0xffffffff if word & 0x80000000 else 0x80000000)


def key_to_number(value):
    return number(value ^ (0x80000000 if value & 0x80000000 else 0xffffffff))


def emit(op, a, b, expected):
    print(op, f'{a & 0xffffffff:08x}', f'{b:08x}', f'{expected:08x}')


rng = random.Random(81)
edge_values = [-2147483648, 2147483647, -1, 0, 1]
for i in range(1, 31):
    edge_values.extend((1 << i) + d for d in range(-3, 4))
    edge_values.extend(-(1 << i) + d for d in range(-3, 4))
for value in edge_values + [rng.randrange(-(1 << 31), 1 << 31) for _ in range(2500)]:
    emit(0, value, 0, words(value))
for scale_bits in [words(0.001223433), words(0.004), words(2.0)] + [
        rng.randrange(32 << 23, 221 << 23) for _ in range(24)]:
    scale = number(scale_bits)
    for value in range(-255, 256, 3):
        emit(1, value, scale_bits, words(value * scale))

for scale_bits, zero in [(words(1 / 255), -128), (words(0.03731), 31)]:
    scale = number(scale_bits)

    def raw_quant(value):
        q = number(words(value / scale))
        rounded = math.floor(abs(q) + 0.5)
        return (rounded if q >= 0 else -rounded) + zero

    thresholds = []
    for target in range(-127, 128):
        low, high = key(words(-512 * scale)), key(words(512 * scale))
        while low < high:
            mid = low + (high - low) // 2
            if raw_quant(key_to_number(mid)) >= target:
                high = mid
            else:
                low = mid + 1
        thresholds.append(low)
        emit(2, target + 128, low, 0)
    boundary_values = [key_to_number(x + d) for x in thresholds for d in (-1, 0, 1)]
    for value in boundary_values + [number(words(rng.uniform(-100, 100))) for _ in range(1000)]:
        emit(3, words(value), 0, min(127, max(-128, raw_quant(value))) & 255)
