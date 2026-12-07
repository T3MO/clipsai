# face_landmark.tflite

- Source: `mediapipe/modules/face_landmark/face_landmark.tflite` inside the official
  wheel `mediapipe-0.10.21-cp312-cp312-manylinux_2_28_x86_64.whl` from PyPI.
- Wheel SHA256 (matches PyPI's published digest):
  `956eb1ebc275c629e61b085b2cab89c3a5b9e93bad1bb107348d98dafb5a4bb5`
- Model SHA256 (checked by `face_landmarks.py` on every load):
  `1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814`
- License: Apache 2.0 (MediaPipe, Google LLC).

Verify yourself:

    pip download --no-deps --only-binary=:all: --python-version 3.12 \
      --platform manylinux_2_28_x86_64 mediapipe==0.10.21
    sha256sum mediapipe-0.10.21-*.whl
    unzip -p mediapipe-0.10.21-*.whl mediapipe/modules/face_landmark/face_landmark.tflite | sha256sum
