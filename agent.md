# CARDION — Project Instructions

## Project Objective
Build an experimental Android application that investigates heartbeat detection using smartphone sensors and machine learning.

## Technology
- Kotlin
- Android SDK
- Python for research and model training
- TensorFlow Lite for on-device ML inference
- Git for version control

## Research Repositories
- research/OpenSCG
- research/MSCardio
- research/Horus
- research/PulseDroid

## Mandatory Rules
1. Never modify original research repositories.
2. Audit source code before reusing any implementation.
3. Check licenses and attribution requirements.
4. Never invent experimental results.
5. Never claim medical-grade accuracy.
6. Never present experimental outputs as medical evidence.
7. Preserve the experimental medical disclaimer throughout the app.
8. Do not estimate BP without a documented, independently evaluated methodology.
9. Keep research experiments reproducible.
10. Never delete datasets or original recordings without permission.

## Development Strategy
- Audit all four repositories independently.
- Identify compatible signal-processing algorithms.
- Compare traditional filtering against ML and CNN approaches.
- Keep chest and wrist experiments separate.
- Use participant-independent training and testing.
- Validate against reference measurements.
- Integrate only evaluated components into the Android application.

## Reporting
After every major task:
- Explain files changed.
- List experiments performed.
- Report actual test results.
- Identify limitations.
- State the next recommended task.

## Medical Safety
CARDION is an experimental research project, not a medical device.
All readings are experimental estimates and must never be used for diagnosis or treatment.