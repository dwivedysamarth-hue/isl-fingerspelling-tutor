/**
 * Feature normalization — THE ONLY PLACE THIS MATH EXISTS IN THE PROJECT.
 *
 * Training data recording, live inference, everything must call this exact
 * function. Do not re-derive this math anywhere else (e.g. in a Python
 * script) — see BUILDING_GUIDE.md / BUILD/CONTEXT.md for why: a second
 * implementation risks a silent train/inference mismatch where the model
 * just performs near-randomly with no error ever thrown.
 *
 * Spec:
 *   wrist = landmark[0]
 *   translate every landmark so the wrist is the origin
 *   scale = distance(wrist, landmark[9])   // middle finger MCP
 *   divide every translated coordinate by scale
 *   flatten to [x0,y0,z0, x1,y1,z1, ..., x20,y20,z20] -> length 63
 */

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

/** Expected number of landmarks MediaPipe Hand Landmarker returns per hand. */
export const NUM_LANDMARKS = 21;

/** Expected length of the flattened, normalized feature vector (21 * 3). */
export const FEATURE_VECTOR_LENGTH = NUM_LANDMARKS * 3;

/**
 * Normalize a single hand's 21 raw MediaPipe landmarks into a
 * translation- and scale-invariant 63-length feature vector.
 *
 * Throws if `landmarks` is not exactly 21 points, or if the wrist-to-
 * middle-MCP distance is ~0 (degenerate input — e.g. a single frozen
 * point), since dividing by that scale would produce Infinity/NaN.
 */
export function normalizeHandLandmarks(landmarks: Point3D[]): Float32Array {
  if (landmarks.length !== NUM_LANDMARKS) {
    throw new Error(
      `normalizeHandLandmarks: expected ${NUM_LANDMARKS} landmarks, got ${landmarks.length}`
    );
  }

  const wrist = landmarks[0];
  const middleMcp = landmarks[9];

  const scale = Math.sqrt(
    (middleMcp.x - wrist.x) ** 2 +
    (middleMcp.y - wrist.y) ** 2 +
    (middleMcp.z - wrist.z) ** 2
  );

  if (!Number.isFinite(scale) || scale < 1e-6) {
    throw new Error(
      `normalizeHandLandmarks: degenerate scale (${scale}) — wrist and middle MCP are coincident or input is invalid`
    );
  }

  const features = new Float32Array(FEATURE_VECTOR_LENGTH);

  for (let i = 0; i < NUM_LANDMARKS; i++) {
    const point = landmarks[i];
    const offset = i * 3;
    features[offset] = (point.x - wrist.x) / scale;
    features[offset + 1] = (point.y - wrist.y) / scale;
    features[offset + 2] = (point.z - wrist.z) / scale;
  }

  return features;
}

/**
 * Mirrors landmarks horizontally (reflects across the image's vertical
 * center line: x' = 1 - x). Used to canonicalize hand chirality before
 * classification: the model was trained on one hand's samples only, so
 * a detected hand of the opposite chirality gets mirrored to match that
 * geometry before normalizeHandLandmarks() runs. Only x is flipped;
 * y and z (and therefore depth/vertical structure) are untouched.
 */
export function mirrorLandmarksHorizontally(landmarks: Point3D[]): Point3D[] {
  return landmarks.map((p) => ({ ...p, x: 1 - p.x }));
}