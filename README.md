# 局域网 TTS MCP 服务（F5-TTS + 本地 GPU）

把文字转成语音的本地 MCP 服务。服务跑在一台有 NVIDIA GPU 的机器上，用 F5-TTS 推理，
局域网内其它机器通过 **MCP（Streamable HTTP）** 或 **HTTP 接口** 上传文字、拿回音频。

## 目录结构

```
tts-mcp/
├── server.py          # 服务主程序（MCP + 音频下载端点）
├── config.json        # 配置（端口/音色/采样率等）
├── requirements.txt   # Python 依赖清单
├── run.bat            # Windows 一键启动脚本
├── voice/             # 放参考音频（固定音色）的目录，见 voice/README.md
├── models/            # F5-TTS 模型权重（首次运行自动下载缓存）
└── output/            # 生成的音频文件
```

## 安装与启动

```powershell
# 1. 建虚拟环境
python -m venv .venv

# 2. 先装 CUDA 版 torch（GPU 必需，见 requirements.txt 里的说明）
.venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 3. 装其余依赖
.venv\Scripts\python -m pip install -r requirements.txt
```

Windows 直接双击 `run.bat`，或：

```powershell
.venv\Scripts\python.exe server.py
```

首次启动会自动下载 F5-TTS 模型（约 1GB），并加载到 GPU。

启动成功后的端点（把 `<本机IP>` 换成你电脑的局域网 IP）：

- MCP 端点：`http://<本机IP>:8765/mcp`
- 音频下载：`http://<本机IP>:8765/audio/<文件名>.wav`
- 健康检查：`http://<本机IP>:8765/health`

## 配置

`config.json`（`ref_text` 填参考音频里说的那句话；留空则自动转写）：

```json
{
  "host": "0.0.0.0",
  "port": 8765,
  "device": "cuda",
  "ref_file": "voice/ref.wav",
  "ref_text": "这里是参考音频里说的那句话",
  "output_dir": "output",
  "sample_rate": 24000,
  "speed": 1.0,
  "return_base64_by_default": false
}
```

| 字段 | 默认 | 说明 |
|---|---|---|
| `host` | `0.0.0.0` | 监听地址，保持 0.0.0.0 即可让局域网访问 |
| `port` | `8765` | 端口 |
| `device` | `cuda` | `cuda`=GPU，`cpu`=CPU |
| `ref_file` | `voice/ref.wav` | 固定音色的参考音频路径 |
| `ref_text` | `""` | 参考音频对应的文字（填了克隆更准，留空则自动转写） |
| `output_dir` | `output` | 生成音频保存目录 |
| `sample_rate` | `24000` | 输出采样率 |
| `speed` | `1.0` | 语速倍率，越小越慢 |
| `return_base64_by_default` | `false` | 是否默认在 MCP 结果里附带 base64 音频 |

## 用法

### 1. MCP 工具

工具名：`mcp__tts__speak`

参数：

- `text`（必填）：要合成的文字。
- `speed`（可选）：语速倍率，默认 1.0。
- `return_base64`（可选，默认 false）：为 true 时结果里附带 base64 音频。

返回 JSON，包含 `url`（音频下载地址，推荐）、`path`、`duration_sec`、`sample_rate`，
以及可选的 `base64`。

任何支持 Streamable HTTP 的 MCP 客户端（Claude Desktop / Cline 等）都可以连接
`http://<本机IP>:8765/mcp` 后直接调用该工具。

### 2. 直接 HTTP 接口

```bash
# 合成并直接拿到 WAV 二进制
curl -X POST http://<本机IP>:8765/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"你好，这是克隆出来的声音"}' \
  -o out.wav
```

### 3. 固定音色

把你想用的音色(被克隆的声音)录 5~15 秒（单人、安静环境），存好放在这个路径 `voice/ref.wav`，
并把录音内容填到 `config.json` 的 `ref_text`，克隆效果更好。详见 `voice/README.md`。

## 常见问题

- **其它机器连不上**：Windows 防火墙放行 8765 端口入站：
  ```powershell
  netsh advfirewall firewall add rule name="TTS-MCP" dir=in action=allow protocol=TCP localport=8765
  ```
- **首次启动很慢**：在下载模型，之后会缓存到 `models/`。
- **GPU 不工作 / 报 CUDA 错**：确认 `nvidia-smi` 正常，且 `config.json` 里 `device` 为 `cuda`，torch 装的是 CUDA 版。
- **参考音频是 mp3**：需要安装 ffmpeg（wav 不需要）。
