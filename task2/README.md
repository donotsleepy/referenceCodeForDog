# Task2 VLM Meter Recognition And Leakage Detection

This folder contains the Task2 recognition programs. The recommended script is `task2_vlm_auto.py`.

Current recommended flow:

```text
Open MagicDog RTSP live preview
Press Enter to capture the current frame
Send the captured image to local Ollama or cloud Qwen-VL
Parse one or more returned meter readings and simulated chemical leakage status
Save evidence files
Speak the recognized value or values and leakage status
Press ESC to quit
```

## Files

- `task2_vlm_auto.py`: recommended live preview script. It uses RTSP for camera frames and MagicDog SDK gRPC for TTS.
- `task2_meter_gui.py`: older GUI/debug tool for ROI, OpenCV, and Ollama experiments.

## Environment Check

Run on the Ubuntu host.

```bash
cd ~/magicdog_sdk-1.2.x
conda activate magicdog
```

If `magicdog_python` is not configured:

```bash
export PYTHONPATH=$PWD/lib/x86_64:$PYTHONPATH
export LD_LIBRARY_PATH=$PWD/lib/x86_64:$LD_LIBRARY_PATH
```

Check Python packages:

```bash
python3 - <<'PY'
import cv2
import numpy as np
import magicdog_python
print("cv2 ok", cv2.__version__)
print("numpy ok", np.__version__)
print("magicdog_python ok")
PY
```

Check Ollama and Qwen:

```bash
ollama list
curl http://127.0.0.1:11434/api/generate \
  -d '{"model":"qwen2.5vl:3b","prompt":"只回答 ok","stream":false}'
```

## Network Check

Confirm the Ubuntu host can reach the robot:

```bash
ping 192.168.55.200
```

The script uses:

```text
RTSP camera: rtsp://<robot-ip>:8082
TTS/control: MagicDog SDK gRPC
```

RTSP works in the same way as `example/python_viz/nav_viz.py`.

## Run With Cloud Qwen

The cloud mode uses DashScope/Model Studio OpenAI-compatible API. Web login is not enough for Python; create an API key and export it on Ubuntu:

```bash
export DASHSCOPE_API_KEY="your_api_key_here"
```

Run live preview and send the whole captured frame to cloud Qwen:

```bash
cd ~/magicdog_sdk-1.2.x
conda activate magicdog

python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --vlm-provider qwen-cloud \
  --model qwen3-vl-flash \
  --no-proxy
```

For testing without TTS:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --vlm-provider qwen-cloud \
  --model qwen3-vl-flash \
  --no-proxy \
  --no-tts
```

Cloud Qwen mode supports multiple meters and simulated chemical leakage inspection in one image. According to the Task3 sample, leakage is represented by a specific colored liquid region, such as red or green, placed on the ground or shown as a target image near a box. The program asks the model to return all clear meter readings from left to right, then top to bottom, and also return a leakage status:

```text
leaking
not_leaking
uncertain
```

If multiple values are returned, the CSV `value` column uses comma-separated values, and TTS speaks all values. TTS also speaks whether simulated leakage is detected.

Useful options:

```text
--vlm-provider qwen-cloud
--model qwen3-vl-flash or qwen-vl-max
--qwen-url https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
--qwen-api-key API key; defaults to DASHSCOPE_API_KEY
--no-proxy ignore HTTP proxy environment variables for cloud requests
--force-one-decimal optional, use only if all target temperatures are one decimal
```

## Run With Local Ollama

Local command:

```bash
cd ~/magicdog_sdk-1.2.x
conda activate magicdog

python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --vlm-provider ollama \
  --model qwen2.5vl:3b \
  --vlm-max-side 960
```

Command details:

```text
--local-ip    Ubuntu host IP used by MagicDog SDK/TTS
--robot-ip    MagicDog robot IP
--rtsp-url    optional explicit RTSP video URL
--vlm-provider ollama or qwen-cloud
--model       VLM model name
--vlm-max-side resize image before sending to VLM; lower it if Ollama errors
```

Correct spelling matters. Common mistakes:

```text
-local-ip                       wrong, use --local-ip
--rtsp-urlrtsp://...            wrong, use --rtsp-url rtsp://...
task2_vin_auto.py               wrong, use task2_vlm_auto.py
```

Behavior:

```text
1. A live camera window appears.
2. Aim the camera at the temperature image/meter.
3. Press Enter in the terminal or preview window.
4. The program captures the current frame and calls the selected VLM.
5. MagicDog speaks the recognized value or values.
6. Press Enter again for another capture.
7. Press ESC to exit.
```

If the RTSP URL is different:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --vlm-provider ollama \
  --rtsp-url rtsp://192.168.55.200:8082 \
  --model qwen2.5vl:3b
```

## Test Without TTS

Use this first if you only want to test preview, capture, and model recognition:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --vlm-provider qwen-cloud \
  --model qwen-vl-max \
  --no-tts
```

Local Ollama test:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --vlm-provider ollama \
  --model qwen2.5vl:3b \
  --no-tts
```

This mode does not require `magicdog_python`.

## Custom Speech Text

Default speech:

```text
当前温度为{value}度
```

Custom example:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --model qwen2.5vl:3b \
  --speech-template "第{point}次识别，当前温度为{value}度"
```

Available fields:

```text
{point}
{value}
{confidence}
```

## ROI Crop

Cloud Qwen can recognize the whole frame and multiple meters. If recognition is unstable, crop only the meter area:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --vlm-provider qwen-cloud \
  --model qwen-vl-max \
  --roi 240,180,420,160
```

Local Ollama ROI example:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --vlm-provider ollama \
  --model qwen2.5vl:3b \
  --roi 240,180,420,160
```

ROI format:

```text
x,y,width,height
```

## Output Files

Files are saved under:

```text
competition/task2/captures/
competition/task2/logs/task2_vlm_results.csv
```

Each Enter capture saves:

- `point_N_TIMESTAMP_raw.jpg`: original frame
- `point_N_TIMESTAMP_crop.jpg`: image sent to the VLM
- `point_N_TIMESTAMP_result.jpg`: annotated result image
- `point_N_TIMESTAMP_model_response.txt`: raw model response
- CSV row with point, value, confidence, leak status, leak confidence, leak evidence, and file paths

If you already have an old CSV without leak columns, delete it before the next test:

```bash
rm -f competition/task2/logs/task2_vlm_results.csv
```

## Old Batch Mode

The old fixed-count flow is still available:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --points 5 \
  --model qwen2.5vl:3b \
  --batch
```

Timed batch capture:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --points 5 \
  --model qwen2.5vl:3b \
  --batch \
  --auto \
  --interval 5
```

## SDK Camera Mode

Default mode is RTSP. Only use SDK camera mode if LCM routing and multicast are configured:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --camera-source sdk \
  --points 5 \
  --model qwen2.5vl:3b \
  --batch
```

If you see:

```text
LCM self test failed
```

use RTSP mode.

## Sync From macOS To Ubuntu

From macOS:

```bash
cd /Users/heminghao/Downloads/magicdog_sdk-1.2.x
rsync -av competition/task2/ ubuntu:~/magicdog_sdk-1.2.x/competition/task2/
```

Then on Ubuntu:

```bash
cd ~/magicdog_sdk-1.2.x
chmod +x competition/task2/task2_vlm_auto.py competition/task2/task2_meter_gui.py
```

## Troubleshooting

### No preview window

Check X11/desktop display. On remote SSH, use `ssh -Y`.

Check RTSP with:

```bash
python3 example/python_viz/nav_viz.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200
```

### RTSP camera cannot open

If you see errors like:

```text
Stream timeout triggered
RTSP camera failed: cannot open RTSP stream: rtsp://192.168.55.200:8082
```

first check network reachability:

```bash
ping 192.168.55.200
nc -vz 192.168.55.200 8082
```

Close other programs that may already be using the stream, especially `nav_viz.py` or another `task2_vlm_auto.py` process.

Then test OpenCV RTSP directly:

```bash
python3 - <<'PY'
import cv2
urls = [
    "rtsp://192.168.55.200:8082",
    "rtsp://192.168.55.200:8082/stream",
    "rtsp://192.168.55.200:8082/live",
    "rtsp://192.168.55.200:8082/video",
]
for url in urls:
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    ok_open = cap.isOpened()
    ok_read, frame = cap.read() if ok_open else (False, None)
    print(url, "opened:", ok_open, "read:", ok_read, None if frame is None else frame.shape)
    cap.release()
PY
```

Expected result:

```text
opened: True
read: True (height, width, channels)
```

If `opened: False`, check:

- whether `nav_viz.py` can show video
- whether another program is already using the stream
- whether the RTSP port is really `8082`
- whether the robot IP is really `192.168.55.200`
- whether the robot video service is enabled

`task2_vlm_auto.py` will automatically try:

```text
rtsp://IP:8082
rtsp://IP:8082/stream
rtsp://IP:8082/live
rtsp://IP:8082/video
```

with TCP, UDP, and default FFmpeg RTSP transport.

### Cloud Qwen connection check

If cloud Qwen fails with:

```text
Qwen cloud API request failed: <urlopen error [Errno 111] 连接被拒绝>
```

first check whether the API key exists in the current terminal:

```bash
python3 -c 'import os; key=os.environ.get("DASHSCOPE_API_KEY",""); print("has key:", bool(key), "length:", len(key))'
```

Expected result:

```text
has key: True length: ...
```

If it is false:

```bash
export DASHSCOPE_API_KEY="your_api_key_here"
```

Then test the cloud API directly with `curl`:

```bash
curl -sS https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $DASHSCOPE_API_KEY" \
  -d '{
    "model": "qwen3-vl-flash",
    "messages": [
      {"role": "user", "content": "hello"}
    ],
    "stream": false
  }'
```

If `curl` returns a JSON response with `choices`, the API key, model name, and external network are working. Then run the Task2 program with `--no-proxy`:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --vlm-provider qwen-cloud \
  --model qwen3-vl-flash \
  --qwen-url https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions \
  --no-proxy \
  --no-tts
```

At startup, check these logs:

```text
using VLM provider=qwen-cloud model=qwen3-vl-flash ...
qwen cloud url=https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions no_proxy=True
```

If `curl` works but the program still fails, check for proxy environment variables:

```bash
env | grep -i proxy
```

If there are invalid proxy values, either keep using `--no-proxy`, or clear them:

```bash
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
```

### Ollama error

```bash
systemctl status ollama --no-pager
ollama list
curl http://127.0.0.1:11434/api/generate \
  -d '{"model":"qwen2.5vl:3b","prompt":"只回答 ok","stream":false}'
```

If the saved `*_model_response.txt` contains:

```text
Ollama API request failed: HTTP Error 500
```

the request reached Ollama, but model inference failed. Common causes are GPU/VRAM pressure or too large an image. Try:

```bash
sudo systemctl restart ollama
watch -n 0.5 nvidia-smi
```

Then run with a smaller VLM input:

```bash
python3 competition/task2/task2_vlm_auto.py \
  --robot-ip 192.168.55.200 \
  --camera-source rtsp \
  --model qwen2.5vl:3b \
  --vlm-max-side 640 \
  --no-tts
```

If `640` still fails, try `512`.

### TTS does not speak

Test SDK audio:

```bash
python3 example/python/audio_example.py
```

Press `3` in that example to test TTS.

### TTS says only `当前温度为度`

This means the model returned an empty value or the old script parsed an empty value.

Use the latest `task2_vlm_auto.py`; it normalizes model output and speaks:

```text
第N次识别，未识别到温度
```

when no value is available.

Check the raw model answer:

```bash
ls -lt competition/task2/captures/*_model_response.txt | head
cat competition/task2/captures/point_*_model_response.txt | tail -n 20
```

If the raw response contains the correct number but the script still fails, sync the latest code to Ubuntu again.

### `magicdog_python` not found

```bash
cd ~/magicdog_sdk-1.2.x
export PYTHONPATH=$PWD/lib/x86_64:$PYTHONPATH
export LD_LIBRARY_PATH=$PWD/lib/x86_64:$LD_LIBRARY_PATH
python3 -c "import magicdog_python; print('ok')"
```
