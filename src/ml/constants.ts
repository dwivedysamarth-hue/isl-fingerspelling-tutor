/**
 * Shared constants used across Practice, Challenge, and the prediction
 * pipeline. Pulled out of App.tsx in Phase 6 per the Phase 5 HANDOFF flag
 * ("TRAINED_HAND constant needs to move somewhere more visible/shared").
 */

/**
 * Which hand's landmark geometry the classifier was actually trained on
 * (see training/exported_samples.csv — all samples were recorded
 * right-handed). Live inference mirrors the opposite hand's landmarks to
 * match this before classifying. If a future retraining session records
 * left-hand samples instead, flip this.
 */
export const TRAINED_HAND: "Left" | "Right" = "Right";

/** Full ISL/ASL-chart fingerspelling alphabet, in display/browsing order. */
export const ALPHABET = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
] as const;

export type Letter = (typeof ALPHABET)[number];

/**
 * One-line, factual handshape descriptions per letter (ASL-chart alphabet,
 * matching the ALPHABET above). Shown as a hint under the target letter in
 * Practice mode only — Challenge mode intentionally omits these, since it's
 * meant to test recall rather than teach. Written in plain, descriptive
 * terms (finger positions only) rather than reproducing any particular
 * chart's illustration or wording.
 */
export const HANDSHAPE_HINTS: Record<Letter, string> = {
  A: "Closed fist, thumb resting flat against the side of the fingers.",
  B: "Flat hand, four fingers together pointing up, thumb folded across the palm.",
  C: "Hand curved into a wide C shape.",
  D: "Index finger points up; thumb touches the curled middle finger.",
  E: "Fingers curled down close to the palm, thumb tucked in front.",
  F: "Thumb and index finger touch in a circle; other three fingers extended up.",
  G: "Index finger and thumb point sideways together; other fingers curled in.",
  H: "Index and middle fingers extended together, pointing sideways.",
  I: "Pinky finger up, other fingers curled into the palm.",
  J: "Like I, then trace a small J-shaped curve in the air with the pinky.",
  K: "Index and middle fingers up in a V, thumb touching the middle finger's base.",
  L: "Thumb and index finger form a right angle (an L); other fingers curled.",
  M: "Thumb tucked under three curled fingers — index, middle, and ring.",
  N: "Thumb tucked under two curled fingers — index and middle.",
  O: "Fingers and thumb curve together to form an O.",
  P: "Like K, rotated to point downward.",
  Q: "Like G, rotated to point downward.",
  R: "Index and middle fingers extended and crossed.",
  S: "Closed fist, thumb wrapped across the front of the fingers.",
  T: "Closed fist, thumb tucked between the index and middle fingers.",
  U: "Index and middle fingers extended upward together, side by side.",
  V: "Index and middle fingers extended upward, spread apart in a V.",
  W: "Index, middle, and ring fingers extended upward, spread apart.",
  X: "Index finger curled into a hook shape; other fingers closed.",
  Y: "Thumb and pinky extended outward; other three fingers curled in.",
  Z: "Index finger extended; trace a Z shape in the air.",
};