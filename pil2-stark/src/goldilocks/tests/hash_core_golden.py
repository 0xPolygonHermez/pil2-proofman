# Golden vectors of test_hash_core_cpu.cpp, computed with Python's hashlib and not with this codebase.
# Prints the rows of kSha256Golden and kKeccak256Golden: for the message of n words 7 i + 3, the XOF
# blocks 0, 1 and 2 (hash_core.hpp gives the conventions). Then the rows of kSha256GoldenNodes:
# the SHA-256 tree node of the first n of those words. Then kSha256GoldenXof8 and
# kKeccak256GoldenXof8: xof8 of the first 8 of those words.
# Run: python3 hash_core_golden.py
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


SHA256_K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]
SHA256_IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
M32 = 0xFFFFFFFF


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def sha256_compress(h, block):
    w = list(struct.unpack(">16I", block))
    for t in range(16, 64):
        s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3)
        s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10)
        w.append((w[t - 16] + s0 + w[t - 7] + s1) & M32)
    a, b, c, d, e, f, g, hh = h
    for t in range(64):
        t1 = (hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + SHA256_K[t] + w[t]) & M32
        t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & M32
        a, b, c, d, e, f, g, hh = (t1 + t2) & M32, a, b, c, (d + t1) & M32, e, f, g
    return [(x + y) & M32 for x, y in zip(h, (a, b, c, d, e, f, g, hh))]


def sha256_blocks(data):
    h = SHA256_IV
    for i in range(0, len(data), 64):
        h = sha256_compress(h, data[i:i + 64])
    return struct.pack(">8I", *h)


# hashlib does not expose the compression: this one is checked by rebuilding the padded hash with it.
for n in (0, 1, 55, 56, 63, 64, 65, 119, 120, 300):
    msg = bytes((7 * i + 3) & 0xFF for i in range(n))
    padded = msg + b"\x80" + b"\x00" * ((55 - n) % 64) + struct.pack(">Q", 8 * n)
    assert sha256_blocks(padded) == hashlib.sha256(msg).digest(), n


# A SHA-256 tree node: the words in zero-filled 64-byte blocks, compressed with no padding.
def sha256_node(words):
    data = b"".join(struct.pack("<Q", canon(w)) for w in words)
    data += b"\x00" * (-len(data) % 64)
    return [canon(w) for w in struct.unpack("<4Q", sha256_blocks(data))]


# Grinding's xof8: the 8 words hashed as a tree node, then XOF block 1 of that digest.
def xof8(name, words):
    d = sha256_node(words) if name == "sha256" else digest(name, words)
    return d + xof(name, d, 1)


if __name__ == "__main__":
    for name in ("sha256", "keccak256"):
        print(f"// {name}")
        for n in (0, 1, 7, 8, 9, 16, 17, 34, 137, 300):
            d = digest(name, [7 * i + 3 for i in range(n)])
            out = xof(name, d, 0) + xof(name, d, 1) + xof(name, d, 2)
            rows = [", ".join(f"{w}ULL" for w in out[i:i + 4]) for i in (0, 4, 8)]
            print(f"    {{{n}, {{{rows[0]},\n          {rows[1]},\n          {rows[2]}}}}},")
    print("// sha256 node")
    for n in (8, 12, 16):
        out = sha256_node([7 * i + 3 for i in range(n)])
        print(f"    {{{n}, {{" + ", ".join(f"{w}ULL" for w in out) + "}},")
    for name in ("sha256", "keccak256"):
        print(f"// {name} xof8")
        out = xof8(name, [7 * i + 3 for i in range(8)])
        print("    " + ",\n    ".join(", ".join(f"{w}ULL" for w in out[i:i + 4]) for i in (0, 4)) + ",")
