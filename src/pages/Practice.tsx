import { useEffect, useRef, useState } from "react";
import { usePredictionEngine } from "../hooks/usePredictionEngine";
import { ALPHABET, HANDSHAPE_HINTS, type Letter } from "../ml/constants";
import SignChartCard from "../components/SignChartCard";

interface PracticeProps {
    onBack: () => void;
}

/** How long a correct, stable match is shown before auto-advancing. */
const AUTO_ADVANCE_DELAY_MS = 1200;

function Practice({ onBack }: PracticeProps) {
    const [letterIndex, setLetterIndex] = useState(0);
    const [showReference, setShowReference] = useState(false);
    const targetLetter: Letter = ALPHABET[letterIndex];

    const {
        videoRef,
        canvasRef,
        modelStatus,
        modelError,
        classifierStatus,
        classifierError,
        cameraStatus,
        cameraError,
        handsDetected,
        startCamera,
        smoothedPrediction,
        isStuck,
        resetSmoother,
    } = usePredictionEngine();

    const advanceTimeoutRef = useRef<number | null>(null);
    const isCorrect = smoothedPrediction?.label === targetLetter;

    function goToLetter(index: number) {
        if (advanceTimeoutRef.current !== null) {
            clearTimeout(advanceTimeoutRef.current);
            advanceTimeoutRef.current = null;
        }
        setLetterIndex(index);
        resetSmoother();
    }

    const goPrev = () => goToLetter((letterIndex - 1 + ALPHABET.length) % ALPHABET.length);
    const goNext = () => goToLetter((letterIndex + 1) % ALPHABET.length);

    // Auto-advance to the next letter shortly after a correct, stable match.
    // Free browsing (prev/next/letter strip) still works at any time and
    // cancels/resets this via goToLetter.
    useEffect(() => {
        if (!isCorrect) return;
        advanceTimeoutRef.current = window.setTimeout(() => {
            goToLetter((letterIndex + 1) % ALPHABET.length);
        }, AUTO_ADVANCE_DELAY_MS);
        return () => {
            if (advanceTimeoutRef.current !== null) {
                clearTimeout(advanceTimeoutRef.current);
                advanceTimeoutRef.current = null;
            }
        };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [isCorrect]);

    const cameraReady = modelStatus === "ready";

    let feedbackState: "watching" | "correct" | "retry" = "watching";
    if (isCorrect) feedbackState = "correct";
    else if (smoothedPrediction) feedbackState = "retry";

    return (
        <>
        <main className="practice-page">
            <div className="practice-header">
                <div className="practice-header-row">
                    <button className="back-btn" onClick={onBack}>
                        ← Back
                    </button>
                    <button
                        className="reference-toggle-btn"
                        onClick={() => setShowReference(true)}
                        aria-haspopup="dialog"
                    >
                        Sign chart
                    </button>
                </div>
                <h1>Practice</h1>
            </div>

            <div className="practice-target">
                <span className="practice-target__label">Sign this letter</span>
                <span className="practice-target__letter">{targetLetter}</span>
                <p className="practice-target__hint">{HANDSHAPE_HINTS[targetLetter]}</p>
            </div>

            <div className="camera-frame practice-camera-frame">
                <video ref={videoRef} className="camera-video" playsInline muted />
                <canvas ref={canvasRef} className="camera-canvas" />
                {cameraStatus !== "running" && (
                    <div className="camera-overlay">
                        <p>
                            This app uses your webcam to detect hand shapes locally in
                            your browser. Nothing is uploaded — camera frames never
                            leave your device.
                        </p>
                        <button
                            onClick={startCamera}
                            disabled={!cameraReady || cameraStatus === "starting"}
                        >
                            {!cameraReady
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
                        {classifierStatus === "error" && (
                            <p className="camera-error">Classifier error: {classifierError}</p>
                        )}
                    </div>
                )}
            </div>

            {cameraStatus === "running" && (
                <div className={`feedback-badge feedback-badge--${feedbackState}`}>
                    {feedbackState === "correct" && <>✓ Correct!</>}
                    {feedbackState === "retry" && <>Keep going…</>}
                    {feedbackState === "watching" &&
                        (classifierStatus === "ready"
                            ? handsDetected > 0
                                ? isStuck
                                    ? "Not getting a clear read — try repositioning your hand"
                                    : "Reading your hand…"
                                : "Show your hand to the camera"
                            : "Loading classifier…")}
                </div>
            )}

            <div className="practice-nav">
                <button onClick={goPrev} aria-label="Previous letter">
                    ‹ Prev
                </button>
                <button onClick={goNext} aria-label="Next letter">
                    Next ›
                </button>
            </div>

            <div className="letter-strip">
                {ALPHABET.map((letter, index) => (
                    <button
                        key={letter}
                        className={`letter-chip${index === letterIndex ? " letter-chip--active" : ""}`}
                        onClick={() => goToLetter(index)}
                    >
                        {letter}
                    </button>
                ))}
            </div>
        </main>

        {showReference && (
            <div
                className="reference-modal-backdrop"
                role="dialog"
                aria-modal="true"
                aria-label="Sign chart"
                onClick={() => setShowReference(false)}
            >
                <div className="reference-modal" onClick={(e) => e.stopPropagation()}>
                    <div className="reference-modal-header">
                        <h2>Sign chart</h2>
                        <button
                            className="reference-modal-close"
                            onClick={() => setShowReference(false)}
                            aria-label="Close"
                        >
                            ✕
                        </button>
                    </div>
                    <SignChartCard />
                </div>
            </div>
        )}
        </>
    );
}

export default Practice;