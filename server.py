# -*- coding: utf-8 -*-
"""局域网文字转语音 MCP 服务 (F5-TTS + 本地 GPU)。

端点:
  /mcp              MCP Streamable HTTP 端点
  /tts              POST JSON {"text": "...", "speed": 1.0} -> 直接返回 WAV 二进制
  /audio/{name}.wav GET 下载生成的音频
  /health           GET 健康检查
"""

import asyncio
import base64
import json
import os
import socket
import contextlib
import sys
import threading
import time
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# 把 matplotlib 缓存与 HF 模型下载都固定到项目内，避免写入用户目录的权限/镜像问题
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / "mplconfig"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(BASE_DIR / "models" / "hf_home"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import numpy as np
import soundfile as sf

from mcp.server.mcpserver import MCPServer


class _NullWriter:
    def write(self, *a, **k):
        pass

    def flush(self, *a, **k):
        pass

    def isatty(self):
        return False


_NULL = _NullWriter()


@contextlib.contextmanager
def _quiet():
    """临时屏蔽 F5-TTS 内部的 print(ref_text/gen_text 等) 调试输出。"""
    old = sys.stdout
    sys.stdout = _NULL
    try:
        yield
    finally:
        sys.stdout = old

DEFAULT_CONFIG = {
    "host": "0.0.0.0",
    "port": 8765,
    "device": "cuda",
    "model": "F5TTS_v1_Base",
    "ref_file": "voice/ref.wav",
    "ref_text": "",
    "output_dir": "output",
    "sample_rate": 24000,
    "speed": 1.0,
    "nfe_step": 32,
    "cfg_strength": 2.0,
    "return_base64_by_default": False,
    "public_host": "",
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    p = BASE_DIR / "config.json"
    if p.exists():
        try:
            cfg.update(json.loads(p.read_text(encoding="utf-8")))
        except Exception as e:  # noqa: BLE001
            print(f"[tts] warn: config.json 解析失败, 使用默认配置: {e}", flush=True)
    return cfg


CFG = load_config()
OUTPUT_DIR = BASE_DIR / CFG["output_dir"]
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REF_FILE = BASE_DIR / CFG["ref_file"]

mcp = MCPServer("tts")


# ---------------------------------------------------------------- LAN IP ----
def get_lan_ip() -> str:
    if CFG.get("public_host"):
        return CFG["public_host"]
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:  # noqa: BLE001
        return "127.0.0.1"
    finally:
        s.close()


def base_url() -> str:
    return f"http://{get_lan_ip()}:{CFG['port']}"


# ---------------------------------------------------------------- model -----
_tts = None
_tts_lock = threading.Lock()


def get_tts():
    global _tts
    if _tts is not None:
        return _tts
    with _tts_lock:
        if _tts is None:
            import torch

            print(f"[tts] torch {torch.__version__} | cuda available: {torch.cuda.is_available()}", flush=True)
            device = CFG.get("device", "cuda")
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
                print("[tts] WARN: CUDA 不可用, 回退到 CPU (会很慢)", flush=True)

            from f5_tts.api import F5TTS

            model_dir = str(BASE_DIR / "models")
            with _quiet():
                _tts = F5TTS(
                    model=CFG.get("model", "F5TTS_v1_Base"),
                    device=device,
                    hf_cache_dir=model_dir,
                    use_ema=True,
                )
            print(f"[tts] 模型已加载到 {device}", flush=True)
    return _tts


# ---------------------------------------------------------------- synth -----
_synth_lock = threading.Lock()


def synthesize(text: str, speed: float) -> tuple[np.ndarray, int]:
    tts = get_tts()  # 模型加载不计入合成计时
    print(f"[tts] gen_text: {text}", flush=True)
    t0 = time.time()
    with _synth_lock:
        with _quiet():
            wav, sr, _spec = tts.infer(
                ref_file=str(REF_FILE),
                ref_text=CFG.get("ref_text", ""),
                gen_text=text,
                speed=float(speed),
                nfe_step=int(CFG.get("nfe_step", 32)),
                cfg_strength=float(CFG.get("cfg_strength", 2.0)),
                sway_sampling_coef=-1.0,
                cross_fade_duration=0.15,
                progress=None,
                show_info=lambda *a, **k: None,
                seed=None,
            )
    arr = np.asarray(wav).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=0) if arr.shape[0] > arr.shape[1] else arr.mean(axis=1)
    dt = time.time() - t0
    print(f"[tts] 合成完成: {len(arr) / sr:.2f}s, 用时 {dt:.2f}s (RTF={dt / max(len(arr) / sr, 1e-6):.2f})", flush=True)
    return arr, int(sr)


def to_int16(wav: np.ndarray, target_sr: int, src_sr: int) -> tuple[np.ndarray, int]:
    if target_sr and target_sr != src_sr:
        import torch
        import torchaudio.functional as F

        wav_t = F.resample(
            torch.from_numpy(wav.astype(np.float32)).unsqueeze(0),
            orig_freq=src_sr,
            new_freq=target_sr,
        ).squeeze(0)
        wav = wav_t.numpy()
        src_sr = target_sr
    wav = np.clip(wav, -1.0, 1.0)
    return (wav * 32767.0).astype(np.int16), src_sr


def wav_bytes(wav: np.ndarray, sr: int) -> bytes:
    import io

    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------------------------------------------------------------- MCP tools -
@mcp.tool()
async def speak(
    text: str,
    speed: float = 1.0,
    return_base64: bool = False,
) -> str:
    """把文字合成语音（用本地 GPU + 固定音色）。

    参数:
      text: 要朗读的文字。
      speed: 语速倍率, 1.0 正常, 越大越快。
      return_base64: 是否在结果里附带 base64 音频(默认 false)。

    返回 JSON 字符串, 含 url(音频下载地址, 推荐)/path/duration/base64(可选)。
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("text 不能为空")

    speed = float(speed) if speed else float(CFG.get("speed", 1.0))
    return_base64 = bool(return_base64 or CFG.get("return_base64_by_default", False))

    wav, sr = await asyncio.to_thread(synthesize, text, speed)
    pcm, out_sr = to_int16(wav, int(CFG.get("sample_rate", 24000)), sr)
    data = wav_bytes(pcm, out_sr)

    name = f"{uuid.uuid4().hex}.wav"
    path = OUTPUT_DIR / name
    path.write_bytes(data)

    result = {
        "url": f"{base_url()}/audio/{name}",
        "path": str(path),
        "duration_sec": round(len(pcm) / out_sr, 3),
        "sample_rate": out_sr,
    }
    if return_base64:
        result["base64"] = base64.b64encode(data).decode("ascii")

    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def info() -> str:
    """返回服务信息: 固定音色文件、设备、采样率、端口等。"""
    import torch

    return json.dumps(
        {
            "model": CFG.get("model"),
            "device": CFG.get("device"),
            "cuda_available": bool(torch.cuda.is_available()),
            "ref_file": str(REF_FILE),
            "ref_text": CFG.get("ref_text", ""),
            "sample_rate": CFG.get("sample_rate"),
            "port": CFG.get("port"),
            "base_url": base_url(),
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------- HTTP ------
def build_app():
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    class _LogMiddleware:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                h = {k.decode("latin1"): v.decode("latin1") for k, v in scope.get("headers", [])}
                print(
                    f"[req] {scope['method']} {scope['path']} "
                    f"cl={h.get('content-length')} ct={h.get('content-type')} "
                    f"accept={h.get('accept')} mcpv={h.get('mcp-protocol-version')}",
                    flush=True,
                )
            await self.app(scope, receive, send)

    from mcp.server.transport_security import TransportSecuritySettings

    app = mcp.streamable_http_app(
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False)
    )
    app.add_middleware(_LogMiddleware)

    async def health(request):
        return JSONResponse({"ok": True, "model": CFG.get("model"), "base_url": base_url()})

    async def audio_route(request):
        name = request.path_params["name"]
        if "/" in name or "\\" in name or ".." in name:
            return Response("bad name", status_code=400)
        p = OUTPUT_DIR / name
        if not p.exists():
            return Response("not found", status_code=404)
        return Response(p.read_bytes(), media_type="audio/wav", headers={"Cache-Control": "no-store"})

    async def tts_route(request):
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse({"error": "请求体必须是 JSON"}, status_code=400)
        text = (body.get("text") or "").strip()
        if not text:
            return JSONResponse({"error": "text 不能为空"}, status_code=400)
        speed = float(body.get("speed") or CFG.get("speed", 1.0))
        wav, sr = await asyncio.to_thread(synthesize, text, speed)
        pcm, out_sr = to_int16(wav, int(CFG.get("sample_rate", 24000)), sr)
        return Response(wav_bytes(pcm, out_sr), media_type="audio/wav", headers={"X-Duration-Sec": str(len(pcm) / out_sr)})

    app.routes.append(Route("/health", health, methods=["GET"]))
    app.routes.append(Route("/audio/{name}", audio_route, methods=["GET"]))
    app.routes.append(Route("/tts", tts_route, methods=["POST"]))
    return app


def main():
    import uvicorn

    app = build_app()
    print(f"[tts] 监听 {CFG['host']}:{CFG['port']}")
    print(f"[tts] MCP 端点: http://{get_lan_ip()}:{CFG['port']}/mcp")
    print(f"[tts] 参考音色: {REF_FILE} (存在: {REF_FILE.exists()})")
    uvicorn.run(app, host=CFG["host"], port=int(CFG["port"]), log_level="warning")


if __name__ == "__main__":
    main()
