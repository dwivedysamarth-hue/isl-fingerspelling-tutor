import { useCallback, useEffect, useRef, useState } from "react";
import { useHandLandmarker } from "../hooks/useHandLandmarker";
import { drawHandResults } from "../ml/drawLandmarks";
import {
    normalizeHandLandmarks,
    FEATURE_VECTOR_LENGTH,
} from "../ml/features";

const LETTERS = Array.from({ length: 26 }, (_, i) =>
    String.fromCharCode(65 + i)
);

const MIN_SAMPLES_PER_LETTER = 20;
const RECOMMENDED_SAMPLES_PER_LETTER = 30;

const STORAGE_KEY = "isl-record-samples-v1";

interface Sample {
    label: string;
    features: number[]; // plain array for JSON/localStorage friendliness
}

function loadSamples(): Sample[] {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) return [];
        return parsed;
    } catch (err) {
        console.warn("Record: failed to load saved samples from localStorage", err);
        return [];
    }
}

function saveSamples(samples: Sample[]) {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(samples));
    } catch (err) {
        console.warn("Record: failed to save samples to localStorage", err);
    }
}

function buildCsv(samples: Sample[]): string {
    const header = [
        "label",
        ...Array.from({ length: FEATURE_VECTOR_LENGTH }, (_, i) => `f${i}`),
    ].join(",");
    const rows = samples.map((s) => [s.label, ...s.features].join(","));
    return [header, ...rows].join("\n");
}

function downloadCsv(csv: string, filename: string) {
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

export default function Record() {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const [currentLetter, setCurrentLetter] = useState("A");
    const [samples, setSamples] = useState<Sample[]>(() => loadSamples());
    const [captureFlash, setCaptureFlash] = useState(false);
    const [captureWarning, setCaptureWarning] = useState("");

    const {
        videoRef,
        modelStatus,
        modelError,
        cameraStatus,
        cameraError,
        handsDetected,
        startCamera,
        getLatestLandmarks,
    } = useHandLandmarker({
        onResult: (result) => {
            const canvas = canvasRef.current;
            const video = videoRef.current;
            if (!canvas || !video) return;
            if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
            }
            drawHandResults(canvas, result);
        },
    });

    useEffect(() => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || cameraStatus !== "running") return;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
    }, [cameraStatus, videoRef]);

    useEffect(() => {
        saveSamples(samples);
    }, [samples]);

    const countFor = useCallback(
        (letter: string) => samples.filter((s) => s.label === letter).length,
        [samples]
    );

    const capture = useCallback(() => {
        const landmarks = getLatestLandmarks();
        if (!landmarks) {
            setCaptureWarning("No hand detected — hold your sign steady in frame.");
            return;
        }
        try {
            const features = normalizeHandLandmarks(landmarks);
            setSamples((prev) => [
                ...prev,
                { label: currentLetter, features: Array.from(features) },
            ]);
            setCaptureWarning("");
            setCaptureFlash(true);
            setTimeout(() => setCaptureFlash(false), 150);
        } catch (err) {
            setCaptureWarning(
                err instanceof Error ? err.message : "Capture failed — try again."
            );
        }
    }, [currentLetter, getLatestLandmarks]);

    // Spacebar as a quick-capture shortcut, since recording 500+ samples by
    // mouse click alone is tedious. Ignored while camera isn't running.
    useEffect(() => {
        function onKeyDown(e: KeyboardEvent) {
            if (e.code === "Space" && cameraStatus === "running") {
                e.preventDefault();
                capture();
            }
        }
        window.addEventListener("keydown", onKeyDown);
        return () => window.removeEventListener("keydown", onKeyDown);
    }, [capture, cameraStatus]);

    function undoLast() {
        setSamples((prev) => {
            const idx = [...prev].reverse().findIndex((s) => s.label === currentLetter);
            if (idx === -1) return prev;
            const realIdx = prev.length - 1 - idx;
            return [...prev.slice(0, realIdx), ...prev.slice(realIdx + 1)];
        });
    }

    function clearAll() {
        if (!window.confirm(`Delete all ${samples.length} recorded samples? This cannot be undone.`)) {
            return;
        }
        setSamples([]);
    }

    function exportCsv() {
        const csv = buildCsv(samples);
        downloadCsv(csv, "exported_samples.csv");
    }

    const totalSamples = samples.length;
    const lettersReady = LETTERS.filter(
        (l) => countFor(l) >= MIN_SAMPLES_PER_LETTER
    ).length;

    return (
        <div className="record-page">
            <h1>Data Recording (dev tool — not part of the shipped app)</h1>
            <p className="subtitle">
                Pick a letter, hold the ISL sign for it steady in frame, capture{" "}
                {MIN_SAMPLES_PER_LETTER}–{RECOMMENDED_SAMPLES_PER_LETTER}+ samples
                with slight variation in hand position/distance/rotation between
                captures. Press <kbd>Space</kbd> or click Capture. Progress is saved
                to this browser automatically (survives refresh) until you export
                and clear it.
            </p>

            <div className="record-summary">
                <span>Total samples: {totalSamples}</span>
                <span>
                    Letters at ≥{MIN_SAMPLES_PER_LETTER}: {lettersReady} / 26
                </span>
            </div>

            <div className="letter-grid">
                {LETTERS.map((letter) => {
                    const count = countFor(letter);
                    const state =
                        count === 0 ? "empty" : count < MIN_SAMPLES_PER_LETTER ? "partial" : "ready";
                    return (
                        <button
                            key={letter}
                            className={`letter-btn letter-btn--${state} ${letter === currentLetter ? "letter-btn--active" : ""
                                }`}
                            onClick={() => setCurrentLetter(letter)}
                        >
                            <span className="letter-btn__label">{letter}</span>
                            <span className="letter-btn__count">{count}</span>
                        </button>
                    );
                })}
            </div>

            <div className="record-camera-row">
                <div className={`camera-frame ${captureFlash ? "camera-frame--flash" : ""}`}>
                    <video ref={videoRef} className="camera-video" playsInline muted />
                    <canvas ref={canvasRef} className="camera-canvas" />
                    {cameraStatus !== "running" && (
                        <div className="camera-overlay">
                            <p>Camera preview for recording training samples.</p>
                            <button
                                onClick={startCamera}
                                disabled={modelStatus !== "ready" || cameraStatus === "starting"}
                            >
                                {modelStatus !== "ready"
                                    ? "Loading model…"
                                    : cameraStatus === "starting"
                                        ? "Starting camera…"
                                        : "Start Camera"}
                            </button>
                            {cameraStatus === "error" && (
                                <p className="camera-error">Camera error: {cameraError}</p>
                            )}
                            {modelStatus === "error" && (
                                <p className="camera-error">Model error: {modelError}</p>
                            )}
                        </div>
                    )}
                </div>

                <div className="record-controls">
                    <p className="record-current-letter">
                        Recording: <strong>{currentLetter}</strong> (
                        {countFor(currentLetter)} captured)
                    </p>
                    <p className="record-hands-status">
                        Hands detected: {handsDetected}
                    </p>
                    <button
                        className="record-capture-btn"
                        onClick={capture}
                        disabled={cameraStatus !== "running"}
                    >
                        Capture sample (Space)
                    </button>
                    <button onClick={undoLast} disabled={countFor(currentLetter) === 0}>
                        Undo last {currentLetter}
                    </button>
                    {captureWarning && <p className="camera-error">{captureWarning}</p>}
                </div>
            </div>

            <div className="record-export-row">
                <button onClick={exportCsv} disabled={totalSamples === 0}>
                    Export CSV ({totalSamples} samples)
                </button>
                <button onClick={clearAll} disabled={totalSamples === 0}>
                    Clear all data
                </button>
            </div>
            <p className="record-export-note">
                After exporting, save the downloaded file as{" "}
                <code>training/exported_samples.csv</code> in the repo.
            </p>
        </div>
    );
}