"""
468-point face landmarks with MediaPipe's face_landmark.tflite, run on LiteRT.

Replaces mediapipe.solutions.face_mesh, which MediaPipe removed after 0.10.21 and
which cannot be installed next to pyannote.audio>=4 (protobuf<5 vs protobuf>=5).

Model: mediapipe/modules/face_landmark/face_landmark.tflite from the official
mediapipe 0.10.21 wheel on PyPI (Apache 2.0). Its SHA256 is checked on load.
"""
# standard library imports
import hashlib
import os

# 3rd party imports
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "face_landmark.tflite")
MODEL_SHA256 = "1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814"
INPUT_SIZE = 192
NUM_LANDMARKS = 468
# MediaPipe crops a square ROI 1.5x the detected face box before landmarking
ROI_SCALE = 1.5
FACE_SCORE_THRESHOLD = 0.5


class FaceLandmarkError(Exception):
    pass


class FaceLandmarker:
    """
    Single-face 468-point landmarker for a known face box in an RGB frame.
    """

    def __init__(self, model_path: str = MODEL_PATH, num_threads: int = None):
        with open(model_path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != MODEL_SHA256:
            raise FaceLandmarkError(
                "face_landmark.tflite SHA256 mismatch: got {}, expected {}".format(
                    digest, MODEL_SHA256
                )
            )
        self._interpreter = Interpreter(model_path=model_path, num_threads=num_threads)
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]["index"]
        outputs = self._interpreter.get_output_details()
        # conv2d_21: 1404 = 468 * (x, y, z) in input pixels; conv2d_31: face logit
        self._out_landmarks = next(o["index"] for o in outputs if o["shape"][-1] == 1404)
        self._out_score = next(o["index"] for o in outputs if o["shape"][-1] == 1)

    def landmarks(self, frame: np.ndarray, box) -> np.ndarray:
        """
        Parameters
        ----------
        frame: np.ndarray
            RGB uint8 frame, shape (H, W, 3)
        box: sequence of 4 numbers
            Face bounding box (x1, y1, x2, y2) in frame pixels

        Returns
        -------
        np.ndarray of shape (468, 2) with (x, y) in frame pixels, or None if the
        model does not see a face in the region.
        """
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        side = max(x2 - x1, y2 - y1) * ROI_SCALE
        if side < 2:
            return None
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        rx1, ry1 = int(round(cx - side / 2)), int(round(cy - side / 2))
        side_px = int(round(side))

        # square crop, zero-padded where the ROI leaves the frame
        h, w = frame.shape[:2]
        crop = np.zeros((side_px, side_px, 3), dtype=np.uint8)
        sx1, sy1 = max(rx1, 0), max(ry1, 0)
        sx2, sy2 = min(rx1 + side_px, w), min(ry1 + side_px, h)
        if sx2 <= sx1 or sy2 <= sy1:
            return None
        crop[sy1 - ry1 : sy2 - ry1, sx1 - rx1 : sx2 - rx1] = frame[sy1:sy2, sx1:sx2, :3]

        inp = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        inp = (inp.astype(np.float32) / 255.0)[np.newaxis]
        self._interpreter.set_tensor(self._input, inp)
        self._interpreter.invoke()

        logit = float(self._interpreter.get_tensor(self._out_score).reshape(-1)[0])
        score = 1.0 / (1.0 + np.exp(-logit))
        if score < FACE_SCORE_THRESHOLD:
            return None

        pts = self._interpreter.get_tensor(self._out_landmarks).reshape(NUM_LANDMARKS, 3)
        pts = pts[:, :2] * (side_px / INPUT_SIZE)
        pts[:, 0] += rx1
        pts[:, 1] += ry1
        return pts
