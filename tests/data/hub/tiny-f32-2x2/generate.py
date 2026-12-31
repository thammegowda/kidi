import json
import struct
from pathlib import Path

header = json.dumps(
    {"weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}},
    separators=(",", ":"),
).encode()
header += b" " * (-len(header) % 8)
payload = struct.pack("<Q", len(header)) + header + struct.pack("<4f", 1, 2, 3, 4)
Path(__file__).with_name("model.safetensors").write_bytes(payload)
