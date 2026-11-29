# VisionBeat

Software for VisionBeat AI smart glasses: an in-lens display, a camera, bone-conduction and clip-on speakers, and an AI assistant that gives a voice to people who cannot speak, captions to people who cannot hear, and eyes to people who cannot see.

| For | What the glasses do |
|---|---|
| People who cannot speak | Recognise sign language and gestures and **speak the sentence aloud** through the clip-on speaker, in English, Telugu or Hindi |
| People who cannot hear | Show **live captions** of nearby speech inside the lens |
| People who cannot see | **Describe the scene** and **read text** aloud on request |

All rights reserved. Proprietary software.

## Repository layout

```
ml/        Sign recognition pipeline (Python): landmark extraction, training, evaluation, export to LiteRT
backend/   Cloud API (FastAPI + Claude): signs to sentences, translation, scene description, text reading
android/   Android code (Kotlin), Android 9+:
  core/signcore   pure Kotlin: features, windows, decoder (identical to ml/, checked by golden tests)
  core/hal        hardware layer: camera, lens display, audio routing, wake (phone now, glasses later)
  core/vision     MediaPipe hand tracking + LiteRT sign classifier + power-saving engine
  core/speech     text-to-speech and speech-to-text in en / te / hi
  core/cloud      cloud API client
  app             the VisionBeat glasses app (runs on a phone until the glasses arrive)
  recorder        dataset recorder app for collecting sign videos
docs/      Architecture, dataset protocol, consent form, setup and hardware integration guides
```

## How it works

```mermaid
flowchart LR
    CAM[Camera<br/>RGB day / IR night] --> HT[Hand tracking<br/>MediaPipe, 21 points x 2 hands]
    HT --> FE[134 features per frame]
    FE --> WIN[2-second window]
    WIN --> CLS[Sign classifier<br/>1D-CNN + Transformer, LiteRT]
    CLS --> DEC[Decoder<br/>sign events]
    DEC --> UTT[Utterance<br/>until the wearer pauses]
    UTT --> LLM[Cloud: Claude<br/>signs to a natural sentence]
    UTT -. offline .-> TTS
    LLM --> TTS[Speech in en / te / hi<br/>clip-on speaker]
    MIC[Microphone] --> STT[Speech to text] --> LENS[In-lens display]
    CAM -. photo on request .-> VIS[Cloud: scene description / text reading] --> BONE[Bone-conduction speaker]
```

Sign recognition runs on the glasses, so it is fast, private and works offline. Sentences, translation and scene description use the cloud when available.

## Start here

- [docs/SETUP.md](docs/SETUP.md): set up your computer and phone, build and run everything
- [docs/DATASET_PROTOCOL.md](docs/DATASET_PROTOCOL.md): how to record the sign dataset (for the data collection team)
- [docs/CONSENT_FORM.md](docs/CONSENT_FORM.md): consent form every signer signs before recording
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the system fits together
- [docs/HARDWARE_INTEGRATION.md](docs/HARDWARE_INTEGRATION.md): what to do when the prototype glasses arrive
