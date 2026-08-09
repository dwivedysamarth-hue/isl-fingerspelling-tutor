import { useCallback, useEffect, useRef, useState } from "react";
import {
    HandLandmarker,
    FilesetResolver,
    type HandLandmarkerResult,
    type NormalizedLandmark,
} from "@mediapipe/tasks-vision";

/**
 * Shared MediaPipe Hand Landmarker setup: model loading, camera permission,
 * and a requestAnimationFrame detection loop. Extracted here (rather than
 * duplicated per-page) so Phase 3's Record page and the existing camera
 * preview both use one implementation of this boilerplate. This is a
 * structural refactor only — it does not touch the normalization math in
 * src/ml/features.ts, which remains the single source of truth for that.
 */

export type ModelStatus = "loading" | "ready" | "error";
export type CameraStatus = "idle" | "starting" | "running" | "error";

export interface UseHandLandmarkerOptions {
    /** Called on every processed video frame with the raw MediaPipe result. */
    onResult?: (result: HandLandmarkerResult) => void;
}

export function useHandLandmarker(options: UseHandLandmarkerOptions = {}) {
    const videoRef = useRef<HTMLVideoElement>(null);
    const handLandmarkerRef = useRef<HandLandmarker | null>(null);
    const rafIdRef = useRef<number | null>(null);
    const streamRef = useRef<MediaStream | null>(null);
    const latestLandmarksRef = useRef<NormalizedLandmark[] | null>(null);

    // Keep the latest onResult callback in a ref so the detection loop
    // (started once in startCamera) always calls the current version
    // without needing to restart the loop when the caller re-renders.
    const onResultRef = useRef(options.onResult);
    onResultRef.current = options.onResult;

    const [modelStatus, setModelStatus] = useState<ModelStatus>("loading");
    const [modelError, setModelError] = useState("");
    const [cameraStatus, setCameraStatus] = useState<CameraStatus>("idle");
    const [cameraError, setCameraError] = useState("");
    const [handsDetected, setHandsDetected] = useState(0);

    // Load the MediaPipe Hand Landmarker model once on mount. This only
    // fetches model/wasm assets — it does NOT request camera permission.
    useEffect(() => {
        let cancelled = false;

        async function loadModel() {
            try {
                const vision = await FilesetResolver.forVisionTasks(
                    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.0.1/wasm"
                );
                const landmarker = await HandLandmarker.createFromOptions(vision, {
                    baseOptions: {
                        modelAssetPath:
                            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                        delegate: "GPU",
                    },
                    runningMode: "VIDEO",
                    numHands: 1,
                });
                if (cancelled) {
                    landmarker.close();
                    return;
                }
                handLandmarkerRef.current = landmarker;
                setModelStatus("ready");
            } catch (err) {
                if (cancelled) return;
                console.error("Failed to load Hand Landmarker model:", err);
                setModelError(err instanceof Error ? err.message : String(err));
                setModelStatus("error");
            }
        }

        loadModel();

        return () => {
            cancelled = true;
            handLandmarkerRef.current?.close();
            handLandmarkerRef.current = null;
        };
    }, []);

    // Clean up camera stream + animation loop on unmount.
    useEffect(() => {
        return () => {
            if (rafIdRef.current !== null) cancelAnimationFrame(rafIdRef.current);
            streamRef.current?.getTracks().forEach((t) => t.stop());
        };
    }, []);

    const detectionLoop = useCallback(() => {
        const video = videoRef.current;
        const landmarker = handLandmarkerRef.current;
        if (!video || !landmarker || video.readyState < 2) {
            rafIdRef.current = requestAnimationFrame(detectionLoop);
            return;
        }
        const result = landmarker.detectForVideo(video, performance.now());
        latestLandmarksRef.current = result.landmarks[0] ?? null;
        setHandsDetected(result.landmarks.length);
        onResultRef.current?.(result);
        rafIdRef.current = requestAnimationFrame(detectionLoop);
    }, []);

    const startCamera = useCallback(async () => {
        setCameraStatus("starting");
        setCameraError("");
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "user" },
                audio: false,
            });
            streamRef.current = stream;

            const video = videoRef.current;
            if (!video) return;
            video.srcObject = stream;

            await new Promise<void>((resolve) => {
                video.onloadedmetadata = () => resolve();
            });
            await video.play();

            setCameraStatus("running");
            rafIdRef.current = requestAnimationFrame(detectionLoop);
        } catch (err) {
            console.error("Failed to start camera:", err);
            setCameraError(err instanceof Error ? err.message : String(err));
            setCameraStatus("error");
        }
    }, [detectionLoop]);

    /** Imperative read of the most recent single-hand landmarks (or null). */
    const getLatestLandmarks = useCallback(
        () => latestLandmarksRef.current,
        []
    );

    return {
        videoRef,
        modelStatus,
        modelError,
        cameraStatus,
        cameraError,
        handsDetected,
        startCamera,
        getLatestLandmarks,
    };
}