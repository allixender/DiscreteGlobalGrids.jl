"""Record the structural (monotonic) index of Z7 ids as z7py computes it.

Rows of the output are `z7string,mono`, with `mono = base * 7**L + sum(digit_i *
7**(L - i))` from `z7py.z7.z7_to_monotonic_int`. The sample is fixed by the seed:
thirty digit strings per level 0 to 20, the twelve pentagons of every level, and
for every level the string under each base cell's deleted digit, which names no
cell and still has a slot.

    python record_z7py_monotonic.py

Run from an environment that has z7py.
"""
from pathlib import Path

import numpy as np
from z7py.z7 import monotonic_int_to_z7, z7_to_monotonic_int

OUTPUT = Path(__file__).parent / "vectors" / "z7py_monotonic.csv"
DELETED = (2, 2, 2, 2, 2, 2, 5, 5, 5, 5, 5, 5)


def pack(base, digits):
    value = base << 60
    for i in range(20):
        d = digits[i] if i < len(digits) else 7
        value |= d << (57 - 3 * i)
    return value


def main():
    rng = np.random.default_rng(42)
    strings = []
    for level in range(21):
        for base in range(12):
            strings.append((base, [0] * level))
            if level > 0:
                strings.append((base, [0] * (level - 1) + [DELETED[base]]))
        for _ in range(30):
            strings.append((int(rng.integers(0, 12)),
                            [int(d) for d in rng.integers(0, 7, size=level)]))
    with open(OUTPUT, "w") as f:
        for base, digits in strings:
            raw = np.uint64(pack(base, digits))
            mono = z7_to_monotonic_int(raw, len(digits))
            assert monotonic_int_to_z7(mono, len(digits)) == raw
            f.write(f"{base:02d}{''.join(map(str, digits))},{int(mono)}\n")
    print(OUTPUT, len(strings))


if __name__ == "__main__":
    main()
