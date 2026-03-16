# yolo-detection-base

high performance yolo object detection with cuda acceleration on windows

supports three live capture sources and two inference backends switchable by changing a single define in main.cpp

---

## capture sources

| define | source | format | notes |
|--------|--------|--------|-------|
| `CAPTURE_DIRECTSHOW` | usb capture card | nv12 | fastest path, gpu color conversion |
| `CAPTURE_WEBCAM` | webcam | nv12 or bgr (auto) | auto-detects best available format |
| `CAPTURE_DXGI` | desktop / screen | bgra | same api as obs, very low latency |

## inference backends

| define | backend | notes |
|--------|---------|-------|
| `INFERENCE_GPU` | tensorrt | fp16/fp32 auto, builds engine on first run |
| `INFERENCE_CPU` | opencv dnn | no cuda required, slower |

---

## requirements

- windows 10/11 x64
- visual studio 2022 with c++ and cuda workloads
- cuda 12.3 toolkit
- cudnn 9.6
- tensorrt 10.9
- opencv 4.9 built with cuda support
- any onnx yolo model (v5/v8/v11 format)

the vcxproj expects tensorrt and opencv at the following paths relative to the solution:

```
.vs/deps/TensorRT-10.9.0.34/
.vs/deps/opencv test/build/install/
```

update the `LocalOpenCvRoot` and `LocalTensorRtRoot` properties in the vcxproj if your
dependency layout differs

---

## building

1. open `yolo_detection_base.sln` in visual studio 2022
2. set configuration to `Release | x64`
3. build solution

on first run the tensorrt engine will be compiled for your specific gpu this takes a few
minutes and is cached automatically subsequent runs load the cached engine instantly

---

## usage

1. place your onnx model next to the exe (or update `MODEL_PATH` in main.cpp)
2. select your capture source and inference backend in main.cpp
3. run - detections and fps are printed to the console

---

## gpu compatibility

cuda kernels are compiled for sm_75 (turing) sm_86 (ampere) and sm_89 (ada lovelace)
tensorrt builds a device-specific engine at runtime so any nvidia gpu with tensorrt support
will work correctly regardless of the compile targets
