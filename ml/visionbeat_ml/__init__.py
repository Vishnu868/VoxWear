"""VisionBeat sign recognition pipeline.

Data flow:
    video (RGB or IR)  --extract-->  landmark sequence (.npz)
    landmark sequence  --features--> per-frame feature vectors (134-d)
    feature window     --model-->    sign class probabilities
    probabilities      --streaming-> sign events (class, confidence, top-3, start/end)

The per-frame feature code (features.py), the window resampling (windows.py) and the
streaming decoder (streaming.py) are mirrored line-for-line in the Android app
(android/core/vision). Golden test vectors exported by `visionbeat-ml export` keep the two
implementations in sync.
"""

__version__ = "0.1.0"
