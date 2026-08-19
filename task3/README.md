# Task3 Recorder/Executor

`task3_route_gui.py` is the recommended route design tool for Task 3.
`task3_recorder_executor.py` executes the saved route automatically.

There are two workflows:

- GUI workflow: build/load a map, click route points, assign actions, save a route JSON.
- Executor workflow: run that JSON automatically with navigation, image capture, recognition, and TTS.

The default network settings match `example/python_viz/nav_viz.py`:

```text
local IP: 192.168.55.10
robot IP: 192.168.55.200
RTSP: rtsp://<robot-ip>:8082
```

## Environment

Run on the Ubuntu host connected to the robot network:

```bash
cd ~/magicdog_sdk-1.2.x
conda activate magicdog

export PYTHONPATH=$PWD/lib/x86_64:$PYTHONPATH
export LD_LIBRARY_PATH=$PWD/lib/x86_64:$LD_LIBRARY_PATH
```

For meter recognition, make sure Ollama and the VLM are ready:

```bash
ollama list
curl http://127.0.0.1:11434/api/generate \
  -d '{"model":"qwen2.5vl:3b","prompt":"只回答 ok","stream":false}'
```

For cloud Qwen-VL, set the DashScope API key:

```bash
export DASHSCOPE_API_KEY='your_api_key'
```

## Record

The old keyboard recorder still exists, but the recommended tool is now the GUI:

```bash
python3 competition/task3/task3_route_gui.py \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --vlm-provider qwen-cloud \
  --model qwen-vl-max
```

GUI workflow:

```text
1. Connect.
2. Start Mapping.
3. Use the hold-to-drive buttons or W/A/S/D/T/G keys to manually build the map.
4. Save Map.
5. Refresh Maps and Load Selected.
6. Switch Location and Nav Mode ON.
7. Click the map to add route points.
8. Select a route point and add actions: set_head, capture_meter, capture_leak, speak, sleep.
9. Save the route JSON.
10. Execute the route.
```

The GUI saves both high-level `route_points` and expanded `steps`, so the executor can run it directly.

Old terminal record mode:

```bash
python3 competition/task3/task3_recorder_executor.py record \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --output competition/task3/scripts/task3_final.json
```

Useful keys:

```text
w/s/a/d   move forward/back/left/right
t/g       turn left/right
x         stop
j         start/stop recording a joystick segment
i         record current localization as init_pose
n         record current localization as nav_to
[ / ]     head pitch down/up
\         reset head
h         record current head as set_head
m         capture current frame as capture_meter
l         capture current frame as capture_leak
p         append activate_navigation
o         append switch_location
q         save and quit
```

If ROI is known, pass it during recording:

```bash
python3 competition/task3/task3_recorder_executor.py record \
  --meter-roi 300,160,380,260 \
  --leak-roi 240,200,430,320
```

The generated JSON is intended to be edited by hand if needed.

## Execute

Run a GUI-saved or recorded route automatically:

```bash
python3 competition/task3/task3_recorder_executor.py execute \
  --script competition/task3/scripts/task3_final.json \
  --local-ip 192.168.55.10 \
  --robot-ip 192.168.55.200 \
  --vlm-provider qwen-cloud \
  --model qwen-vl-max
```

Task3 uses the same VLM provider, image preparation, and result normalization strategy as `competition/task2/task2_vlm_auto.py`:

```text
--vlm-provider         ollama or qwen-cloud
--qwen-url             OpenAI-compatible DashScope endpoint
--qwen-api-key         defaults to DASHSCOPE_API_KEY
--no-proxy             ignore proxy environment variables for qwen-cloud
--vlm-max-side          limit the longest side of the image sent to VLM
--vlm-min-side          upscale small crops before VLM recognition
--force-one-decimal     insert one decimal point before the last digit if needed
```

Example:

```bash
python3 competition/task3/task3_recorder_executor.py execute \
  --script competition/task3/scripts/task3_final.json \
  --vlm-provider qwen-cloud \
  --model qwen-vl-max \
  --vlm-max-side 1600 \
  --vlm-min-side 0
```

Outputs are saved under:

```text
competition/task3/captures/
competition/task3/logs/task3_results.csv
```

## Script Step Types

Supported step types:

```text
load_map
switch_location
activate_navigation
init_pose
nav_to
joystick
set_head
capture_meter
capture_leak
speak
sleep
```

Use `nav_to` for normal巡航点位 and short `joystick` segments for the S-shaped cone area if navigation is not stable there.

The executor also accepts the GUI `route_points` format:

```json
{
  "map_name": "task3_map",
  "route_points": [
    {
      "name": "meter_area_1",
      "x": 1.2,
      "y": 0.4,
      "yaw": 1.57,
      "actions": [
        {"type": "set_head", "pitch": -0.2},
        {"type": "capture_meter", "roi": [300, 160, 380, 260]}
      ]
    }
  ]
}
```
