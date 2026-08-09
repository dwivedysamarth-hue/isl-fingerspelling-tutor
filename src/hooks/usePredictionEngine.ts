import { useCallback, useEffect, useRef, useState } from "react";
import { useHandLandmarker } from "./useHandLandmarker";
import { drawHandResults } from "../ml/drawLandmarks";
import { normalizeHandLandmarks, mirrorLandmarksHorizontally } from "../ml/features";
import { loadClassifier, predict, type Prediction } from "../ml/classifier";
import { TemporalSmoother, type SmoothedPrediction } from "../ml/inference";
import { TRAINED_HAND } from "../ml/constants";

/**
 * Wraps the full live-inference pipeline behind one hook:
 *   camera → MediaPipe landmarks → handedness canonicalization →
 *   features.ts normalization → TF.js classifier → temporal smoother
 *
 * Extracted from the Phase 5 debug App.tsx so Practice Mode (and Phase 7's
 * Challenge Mode) can both reuse the exact same pipeline without
 * duplicating it. Does not change any of the locked math in features.ts,
 * classifier.ts, or inference.ts — this is a structural extraction only.
 */

export type ClassifierStatus = "loading" | "ready" | "error";

/** If the hand is missing from the frame for this many consecutive
 * processed frames, treat it as a real drop-out (not a single-frame
 * flicker) and clear the smoother buffer. At ~30fps this is roughly
 * half a second — long enough to ignore momentary MediaPipe misses,
 * short enough that "hide hand, show hand again" actually clears stale
 * frames instead of letting them quietly dilute the next vote. */
const NO_HAND_RESET_FRAMES = 15;

/** If a hand has been detected continuously but no smoothed prediction
 * has resolved for this long, the read is considered "stuck" rather
 * than "still warming up" — the UI can then say so honestly instead of
 * showing an indefinite "watching" state. */
const STUCK_THRESHOLD_MS = 3000;

export function usePredictionEngine() {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const smootherRef = useRef(new TemporalSmoother());
    const isPredictingRef = useRef(false);
    const classifierReadyRef = useRef(false);
    const noHandFrameCountRef = useRef(0);
    const handPresentSinceRef = useRef<number | null>(null);

    const [classifierStatus, setClassifierStatus] = useState<ClassifierStatus>("loading");
    const [classifierError, setClassifierError] = useState("");
    const [rawPrediction, setRawPrediction] = useState<Prediction | null>(null);
    const [smoothedPrediction, setSmoothedPrediction] = useState<SmoothedPrediction | null>(null);
    const [detectedHandedness, setDetectedHandedness] = useState<string>("—");
    const [isStuck, setIsStuck] = useState(false);

    useEffect(() => {
        let cancelled = false;
        loadClassifier()
            .then(() => {
                if (cancelled) return;
                classifierReadyRef.current = true;
                setClassifierStatus("ready");
            })
            .catch((err) => {
                if (cancelled) return;
                console.error("Failed to load classifier:", err);
                setClassifierError(err instanceof Error ? err.message : String(err));
                setClassifierStatus("error");
            });
        return () => {
            cancelled = true;
        };
    }, []);

    const {
        videoRef,
        modelStatus,
        modelError,
        cameraStatus,
        cameraError,
        handsDetected,
        startCamera,
    } = useHandLandmarker({
        onResult: (result) => {
            const canvas = canvasRef.current;
            const video = videoRef.current;
            if (canvas && video) {
                if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                }
                drawHandResults(canvas, result);
            }

            const landmarks = result.landmarks[0];
            if (!landmarks) {
                // No hand in frame. A single missed frame is normal MediaPipe
                // noise and shouldn't wipe out an otherwise-stable read, but a
                // sustained gap means the user actually pulled their hand
                // away — in that case old frames sitting in the smoother
                // buffer are stale and should be cleared, or they'd silently
                // dilute the vote once the hand comes back (this was the
                // "hide hand, show hand, still stuck on watching" bug).
                noHandFrameCountRef.current += 1;
                if (noHandFrameCountRef.current === NO_HAND_RESET_FRAMES) {
                    smootherRef.current.reset();
                    setRawPrediction(null);
                    setSmoothedPrediction(null);
                }
                handPresentSinceRef.current = null;
                setIsStuck(false);
                return;
            }
            noHandFrameCountRef.current = 0;

            // MediaPipe reports which physical hand it detected. The classifier
            // only ever saw TRAINED_HAND's geometry during training, so mirror
            // the opposite hand's landmarks before normalizing — this covers
            // left-handed users and "used my other hand for an awkward letter"
            // cases without needing any new recorded data.
            const handedness = result.handedness[0]?.[0]?.categoryName as
                | "Left"
                | "Right"
                | undefined;
            setDetectedHandedness(handedness ?? "—");

            const canonicalLandmarks =
                handedness && handedness !== TRAINED_HAND
                    ? mirrorLandmarksHorizontally(landmarks)
                    : landmarks;

            if (!classifierReadyRef.current || isPredictingRef.current) return;

            isPredictingRef.current = true;
            (async () => {
                try {
                    const features = normalizeHandLandmarks(canonicalLandmarks);
                    const result = await predict(features);
                    setRawPrediction(result);
                    smootherRef.current.push(result.label, result.confidence);
                    const smoothed = smootherRef.current.getSmoothedPrediction();
                    setSmoothedPrediction(smoothed);

                    // Track how long the hand has been present without a
                    // resolved prediction, so the UI can tell "still warming
                    // up" apart from "genuinely not getting a clear read."
                    if (smoothed) {
                        handPresentSinceRef.current = null;
                        setIsStuck(false);
                    } else {
                        const now = performance.now();
                        if (handPresentSinceRef.current === null) {
                            handPresentSinceRef.current = now;
                        } else if (now - handPresentSinceRef.current >= STUCK_THRESHOLD_MS) {
                            setIsStuck(true);
                        }
                    }
                } catch (err) {
                    console.error("Prediction failed:", err);
                } finally {
                    isPredictingRef.current = false;
                }
            })();
        },
    });

    useEffect(() => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || cameraStatus !== "running") return;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
    }, [cameraStatus, videoRef]);

    /** Clears the temporal smoothing buffer and current predictions — call
     * this whenever the target letter changes so a stale streak from the
     * previous letter can't falsely register as a match on the new one. */
    const resetSmoother = useCallback(() => {
        smootherRef.current.reset();
        setRawPrediction(null);
        setSmoothedPrediction(null);
        handPresentSinceRef.current = null;
        setIsStuck(false);
    }, []);

    return {
        videoRef,
        canvasRef,
        modelStatus,
        modelError,
        classifierStatus,
        classifierError,
        cameraStatus,
        cameraError,
        handsDetected,
        detectedHandedness,
        startCamera,
        rawPrediction,
        smoothedPrediction,
        /** True once a hand has been continuously present for
         * STUCK_THRESHOLD_MS without a smoothed prediction resolving —
         * signals "not getting a clear read" rather than "still warming
         * up," so the UI can say so instead of showing indefinite
         * "watching" with no way out. */
        isStuck,
        resetSmoother,
    };
}