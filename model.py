"""Offline experimental JPEG embedding and authenticated recovery."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from struct import Struct, pack
from time import perf_counter

import jpegio
import numpy as np
from PIL import Image
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from reedsolo import RSCodec, ReedSolomonError

HEADER = Struct(">BQHB12s")
HEADER_PARITY = 39
HEADER_N = HEADER.size + HEADER_PARITY
PAYLOAD_N = 63
PAYLOAD_K = 39
GROUPS = 64
Q0 = 95
DEVELOPMENT = ((82, 0), (70, 0))
FREQUENCY = (1, 2)
HEADER_FREQUENCY = (0, 1)

@dataclass(frozen=True)
class Protocol:
    multiplier: int = 5
    erasure: float = 0.08
    distortion: float = 0.65
    failure: float = 0.8

@dataclass
class Layout:
    y: np.ndarray
    x: np.ndarray
    groups: list
    header: np.ndarray

def layout(width, height):
    rows, columns = height // 8, width // 8
    y, x = np.indices((rows, columns)).reshape(2, -1) * 8
    slots = np.arange(len(y))
    if len(slots) < 8 * HEADER_N:
        raise ValueError("Insufficient cover dimensions")
    header = np.linspace(0, len(slots) - 1, 8 * HEADER_N, dtype=int)
    payload = np.setdiff1d(slots, header, assume_unique=True)
    return Layout(y, x, np.array_split(payload, GROUPS), header)

def jpeg_bytes(image, quality=Q0, subsampling=0):
    output = BytesIO()
    image.save(output, format="JPEG", quality=quality, subsampling=subsampling)
    return output.getvalue()

def rgb(data):
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")

def read_jpeg(data, path):
    path.write_bytes(data)
    return jpegio.read(str(path))

def write_jpeg(reference, path):
    jpegio.write(reference, str(path))
    return path.read_bytes()

def recompress(data, profile):
    for quality, sampling in profile:
        data = jpeg_bytes(rgb(data), quality, sampling)
    return data

def step(reference, frequency, multiplier):
    return int(reference.quant_tables[0][frequency]) * multiplier

def protocol_aad(protocol, width, height, header):
    return b"JPEG-study-v1" + pack(">HHB", width, height, protocol.multiplier) + header

def lattice(values, bit, delta):
    return delta * (2 * np.floor((values / delta - bit) / 2 + .5).astype(int) + bit)

def positions(grid, frequency):
    return grid.y + frequency[0], grid.x + frequency[1]

def dequantized(jpeg, grid, frequency):
    return jpeg.coef_arrays[0][positions(grid, frequency)] * step(jpeg, frequency, 1)

def plan(reference, grid, scratch, protocol):
    started = perf_counter()
    y, x = positions(grid, FREQUENCY)
    delta = step(reference, FREQUENCY, protocol.multiplier)
    values = dequantized(reference, grid, FREQUENCY)
    original = reference.coef_arrays[0][y, x].copy()
    energy = np.zeros(len(y))
    for u, v in ((0,1), (1,0), (1,1), (1,2), (2,1), (2,2), (0,3), (3,0)):
        energy += dequantized(reference, grid, (u,v)).astype(float) ** 2
    energy = np.log1p(energy)
    spread = np.percentile(energy, 75) - np.percentile(energy, 25)
    activity = (energy - np.median(energy)) / (spread + 1e-9)
    margin = np.full(len(y), np.inf)
    cost = np.zeros(len(y))
    quantizer = step(reference, FREQUENCY, 1)
    payload = np.concatenate(grid.groups)
    try:
        for bit in (0, 1):
            targets = lattice(values, bit, delta)
            cost = np.maximum(cost, (targets - values).astype(float)**2)
            # One modified luminance coefficient per nonheader block. Probe all
            # independent blocks in one 4:4:4 round trip for each bit/profile.
            reference.coef_arrays[0][y[payload], x[payload]] = targets[payload] // quantizer
            probe = write_jpeg(reference, scratch)
            for channel in DEVELOPMENT:
                received = read_jpeg(recompress(probe, (channel,)), scratch)
                movement = np.abs(dequantized(received, grid, FREQUENCY) - targets)
                margin = np.minimum(margin, delta / 2 - movement)
    finally:
        reference.coef_arrays[0][y, x] = original
    cost /= (1 + np.maximum(activity, 0)) * delta**2
    penalty = protocol.distortion * cost
    robustness = margin/delta - protocol.failure*(margin <= 0)
    return {
        "activity": activity, "margin": margin, "cost": cost, "seconds": perf_counter()-started,
        "raster": np.arange(GROUPS), "texture": ranking(grid, activity),
        "adaptive": ranking(grid, robustness-penalty),
        "no_margin": ranking(grid, -penalty), "no_distortion": ranking(grid, robustness),
    }

def ranking(grid, scores):
    return np.argsort([-float(np.mean(scores[group])) if len(group) else np.inf
                       for group in grid.groups], kind="stable")

def interleave(matrix, enabled):
    return matrix.T.ravel() if enabled else matrix.ravel()

def uninterleave(vector, rows, enabled):
    return vector.reshape(PAYLOAD_N, rows).T if enabled else vector.reshape(rows, PAYLOAD_N)

def payload_blocks(length):
    return (length + 16 + PAYLOAD_K - 1) // PAYLOAD_K

def capacity(grid):
    count = sum(len(group) for group in grid.groups)
    return max(0, count//(8*PAYLOAD_N)*PAYLOAD_K-16)

def payload_slots(grid, bitmap):
    selected = [group for g, group in enumerate(grid.groups) if (bitmap >> g) & 1]
    return np.concatenate(selected) if selected else np.empty(0, dtype=int)

def bits(data):
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))

def embed(reference, grid, width, height, message, aes, nonce, protocol, order, scratch,
          use_interleave=True):
    started = perf_counter()
    blocks = payload_blocks(len(message))
    required = blocks * PAYLOAD_N * 8
    if required > sum(map(len, grid.groups)):
        return None
    bitmap = 0
    slots = 0
    for g in order:
        bitmap |= 1 << int(g)
        slots += len(grid.groups[g])
        if slots >= required:
            break
    chosen = payload_slots(grid, bitmap)[:required]
    header = HEADER.pack(1, bitmap, len(message), int(use_interleave), nonce)
    sealed = aes.encrypt(nonce, message, protocol_aad(protocol, width, height, header))
    padded = sealed.ljust(blocks * PAYLOAD_K, b"\0")
    code = RSCodec(PAYLOAD_N - PAYLOAD_K, nsize=PAYLOAD_N)
    matrix = np.stack([np.frombuffer(bytes(code.encode(padded[j:j+PAYLOAD_K])), dtype=np.uint8)
                       for j in range(0, len(padded), PAYLOAD_K)])
    payload = interleave(matrix, use_interleave).tobytes()
    control = bytes(RSCodec(HEADER_PARITY, nsize=HEADER_N).encode(header))
    coding = perf_counter() - started
    patches = []
    try:
        for selected, data, frequency, multiplier in (
            (grid.header, control, HEADER_FREQUENCY, 10),
            (chosen, payload, FREQUENCY, protocol.multiplier),
        ):
            y, x = positions(grid, frequency)
            y, x = y[selected], x[selected]
            previous = reference.coef_arrays[0][y, x].copy()
            patches.append((y, x, previous))
            quantizer = step(reference, frequency, 1)
            target = lattice(previous * quantizer, bits(data), quantizer * multiplier)
            reference.coef_arrays[0][y, x] = target // quantizer
        data = write_jpeg(reference, scratch)
    finally:
        for y, x, previous in patches:
            reference.coef_arrays[0][y, x] = previous
    return data, control, payload, bitmap, coding, perf_counter()-started-coding

def extract(jpeg, grid, indices, frequency, delta, threshold):
    position = dequantized(jpeg, grid, frequency)[indices] / delta
    nearest = np.floor(position + .5).astype(int)
    flagged = (.5 - np.abs(position-nearest)) < threshold
    return np.packbits(nearest % 2), flagged.reshape(-1,8).any(axis=1)

def decode(rs, word, erasures):
    return bytes(rs.decode(word.tobytes(), erase_pos=np.flatnonzero(erasures).tolist())[0])

def recover(jpeg, grid, width, height, aes, protocol, reference_q, truth=None, erasure=None):
    started = perf_counter()
    stat = {}
    threshold = protocol.erasure if erasure is None else erasure
    # The receiver uses public reference quantizers configured with the protocol,
    # and the received JPEG tables only to dequantize its own coefficients.
    header_word, flags = extract(jpeg, grid, grid.header, HEADER_FREQUENCY,
                                 int(reference_q[HEADER_FREQUENCY])*10, threshold)
    try:
        header = decode(RSCodec(HEADER_PARITY,nsize=HEADER_N), header_word, flags)
        version, bitmap, length, profile, nonce = HEADER.unpack(header)
        if version != 1 or profile not in (0,1) or length > capacity(grid):
            return None, "header", stat
        selected = payload_slots(grid, bitmap)
        blocks = payload_blocks(length)
        required = blocks * PAYLOAD_N * 8
        if len(selected) < required:
            return None, "header", stat
    except ReedSolomonError:
        return None, "header", stat
    stat["header_ms"] = (perf_counter()-started)*1000
    payload_start = perf_counter()
    payload, flagged = extract(jpeg, grid, selected[:required], FREQUENCY,
                               int(reference_q[FREQUENCY])*protocol.multiplier, threshold)
    matrix = uninterleave(payload, blocks, bool(profile))
    flags = uninterleave(flagged, blocks, bool(profile))
    stat["erasures"] = float(flagged.mean())
    if truth is not None and len(truth) == len(payload):
        expected = np.frombuffer(truth,dtype=np.uint8)
        stat["ber"] = float(np.mean(np.unpackbits(payload ^ expected)))
        errors = matrix != uninterleave(expected,blocks,bool(profile))
        stat["codewords"] = [[int((row & ~flag).sum()), int(flag.sum())]
                             for row,flag in zip(errors,flags)]
    try:
        rs = RSCodec(PAYLOAD_N-PAYLOAD_K,nsize=PAYLOAD_N)
        corrected = b"".join(decode(rs, word, mask) for word,mask in zip(matrix,flags))
    except ReedSolomonError:
        stat["payload_ms"] = (perf_counter()-payload_start)*1000
        return None, "payload", stat
    stat["payload_ms"] = (perf_counter()-payload_start)*1000
    authentication_start = perf_counter()
    aad = protocol_aad(protocol,width,height,header)
    try:
        plain = aes.decrypt(nonce,corrected[:length+16],aad)
    except InvalidTag:
        stat["auth_ms"] = (perf_counter()-authentication_start)*1000
        return None, "tag", stat
    stat["auth_ms"] = (perf_counter()-authentication_start)*1000
    return plain, "success", stat
