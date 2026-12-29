#!/usr/bin/env python3
"""Local smoke test: text, tiny synthetic image, image larger than visual profile."""
import os
import json
import struct
import zlib
import base64
import urllib.request
import urllib.error

BASE = os.getenv("API_BASE", "http://127.0.0.1:8000/v1")
MODEL = os.getenv("MODEL_ID", "llm")

def make_png(w, h):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data) & 0xffffffff)
    row = b"\x00" + b"\xff\x00\x00" * (w // 2) + b"\x00\x00\xff" * (w - w // 2)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b"")

def request(label, content, stream=False):
    body = {"model": MODEL, "messages": [{"role":"user","content":content}], "max_tokens": 64, "stream": stream}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    print("\n==", label, "==", flush=True)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            if stream:
                for line in resp:
                    if line.startswith(b"data:"):
                        print(line.decode().rstrip())
            else:
                print(json.dumps(json.loads(resp.read()), ensure_ascii=False, indent=2))
    except urllib.error.HTTPError as e:
        print(e.code, e.read().decode())
        raise

if __name__ == "__main__":
    request("text", "请用一句话介绍边缘计算。")
    for size in [336, 1344]:
        url = "data:image/png;base64," + base64.b64encode(make_png(size,size)).decode()
        request(f"vision {size}x{size}", [{"type":"image_url","image_url":{"url":url}},{"type":"text","text":"请描述图片左右两边的颜色。"}])
    request("text streaming", "用一句话解释GPU。", stream=True)
