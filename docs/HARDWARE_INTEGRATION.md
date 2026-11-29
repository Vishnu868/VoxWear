# Hardware integration: when the prototype arrives

Prototype platform (from the manufacturer): UNISOC W517 Gen2, Android 9 (API 28), 4 GB RAM / 32 GB storage, Camera2 API, MediaPipe Tasks confirmed to run, no NDK in the current build. RGB path via an external ISP (4:3, up to 720p in that mode), Smart IR path at 640x480 native, temple speaker plus a clip-on Bluetooth speaker.

## 1. First day

1. Install the debug APK of the VisionBeat app (see SETUP.md). It runs as-is on Android 9 with the phone implementations, as long as the RGB camera is exposed through Camera2 as a normal back camera.
2. Check the basics: does the camera open? Does hand tracking run (header shows "hands 1" or "hands 2")? What FPS does it reach? Does text appear on the lens display (if the lens is driven as the normal Android display)?
3. Record 2-3 minutes of RGB and IR video with hands moving at chest height, and run them through `visionbeat-ml extract`. Check how often hands are found.

## 2. Glasses implementations (android/core/hal)

Add these classes and return them from `HardwareFactory.create` when running on the glasses (detect by `Build.MODEL` / `Build.DEVICE`):

| Interface | Glasses implementation |
|---|---|
| `FrameSource` (RGB) | Camera2 or CameraX on the RGB camera ID, 4:3, ~640x480 analysis stream; stills at full resolution |
| `FrameSource` (IR) | Camera2 on the IR camera ID, 640x480 native, `infrared = true` |
| `LensDisplay` | Render text to the lens display (via the manufacturer's display API or a Presentation on the secondary display), single colour |
| `AudioRouter` | `privateDevice()` = temple speaker; `publicDevice()` = connected clip-on Bluetooth speaker |
| `WakeSource` | The hardware wake button (find its key code with `adb shell getevent -l`) |

Ask the manufacturer for: camera IDs for each path, how the lens display is driven, the wake button key code, and the ambient light sensor (to switch RGB / IR automatically).

## 3. IR (night) path

MediaPipe's hand model cannot be retrained, and it is unreliable on IR images. Plan:

1. Record IR clips on the prototype (same protocol, `dark_ir` lighting).
2. Label hand keypoints on a subset (or use RGB+IR synchronized frames: run MediaPipe on the RGB frame and transfer the points to the IR frame, after calibrating the two cameras), and train a hand keypoint model that can be retrained (for example RTMPose, Apache 2.0) on IR images.
3. Train a separate IR sign classifier (`data.camera: ir`).
4. Switch between paths with the ambient light sensor.

## 4. Benchmarks to run on the chip

```bash
adb push visionbeat_sign.tflite hand_detector.tflite hand_landmarks_detector.tflite /data/local/tmp/
adb shell /data/local/tmp/benchmark_model --graph=/data/local/tmp/visionbeat_sign.tflite --num_threads=2
```

Record for each model: latency on CPU (1 and 4 threads) and GPU, plus battery drain over 30 minutes at 15 FPS, 30 FPS and in idle mode (5 FPS). Targets: hand tracking >= 15 FPS with one hand; sign classifier < 10 ms.

## 5. Android 9 notes

- `minSdk` is already 28; everything used is available on Android 9.
- `MediaPlayer.setPreferredDevice` (used to route speech to the clip-on speaker) is available from API 28.
- On-device speech recognition and Telugu / Hindi voices depend on what the glasses' Android build includes. If they are missing, use cloud speech-to-text and ship voices with the app.
