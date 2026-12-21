# Golden vectors of test_bytehash_cpu.cpp, computed with Python's hashlib and not with this codebase.
# Prints the rows of kSha256Golden and kKeccak256Golden: for the message of n words 7 i + 3, the XOF
# blocks 0, 1 and 2 (bytehash_core.hpp gives the conventions).
# Run: python3 bytehash_golden.py
import hashlib
import struct

P = 0xFFFFFFFF00000001
M = (1 << 64) - 1


def rol(x, n):
    return ((x << n) | (x >> (64 - n))) & M if n else x


def keccak_f(a):
    rcs, r = [], 1
    for _ in range(24):
        rc = 0
        for j in range(7):
            if r & 1:
                rc ^= 1 << ((1 << j) - 1)
            r = ((r << 1) ^ (0x71 if r & 0x80 else 0)) & 0xFF
        rcs.append(rc)
    for rc in rcs:
        c = [a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20] for x in range(5)]
        d = [c[(x + 4) % 5] ^ rol(c[(x + 1) % 5], 1) for x in range(5)]
        a = [a[i] ^ d[i % 5] for i in range(25)]
        b = [0] * 25
        x, y = 1, 0
        b[0] = a[0]
        for t in range(24):
            nx, ny = y, (2 * x + 3 * y) % 5
            b[nx + 5 * ny] = rol(a[x + 5 * y], ((t + 1) * (t + 2) // 2) % 64)
            x, y = nx, ny
        a = [b[i] ^ (~b[(i // 5) * 5 + (i + 1) % 5] & M & b[(i // 5) * 5 + (i + 2) % 5]) for i in range(25)]
        a[0] ^= rc
    return a


# The Keccak sponge with rate 136 bytes and domain byte `pad`: 0x06 is SHA3-256, 0x01 is Keccak-256.
def keccak(data, pad):
    data = bytearray(data)
    data.append(pad)
    while len(data) % 136:
        data.append(0)
    data[-1] |= 0x80
    a = [0] * 25
    for off in range(0, len(data), 136):
        blk = struct.unpack("<17Q", data[off:off + 136])
        for i in range(17):
            a[i] ^= blk[i]
        a = keccak_f(a)
    return struct.pack("<25Q", *a)[:32]


# hashlib has no Keccak-256: the sponge is checked against its SHA3-256 and two known Keccak-256 digests.
for n in list(range(0, 300, 7)) + [135, 136, 137, 271, 272, 273]:
    msg = bytes((i * 131 + n) & 0xFF for i in range(n))
    assert keccak(msg, 0x06) == hashlib.sha3_256(msg).digest(), n
assert keccak(b"", 0x01).hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
assert keccak(b"abc", 0x01).hex() == "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"

HASHES = {
    "sha256": lambda b: hashlib.sha256(b).digest(),
    "keccak256": lambda b: keccak(b, 0x01),
}


def canon(x):
    return x - P if x >= P else x


def digest(name, words):
    d = HASHES[name](b"".join(struct.pack("<Q", canon(w)) for w in words))
    return [canon(w) for w in struct.unpack("<4Q", d)]


def xof(name, d, block):
    return d if block == 0 else digest(name, d + [block])


if __name__ == "__main__":
    for name in ("sha256", "keccak256"):
        print(f"// {name}")
        for n in (0, 1, 7, 8, 9, 16, 17, 34, 137, 300):
            d = digest(name, [7 * i + 3 for i in range(n)])
            out = xof(name, d, 0) + xof(name, d, 1) + xof(name, d, 2)
            rows = [", ".join(f"{w}ULL" for w in out[i:i + 4]) for i in (0, 4, 8)]
            print(f"    {{{n}, {{{rows[0]},\n          {rows[1]},\n          {rows[2]}}}}},")
