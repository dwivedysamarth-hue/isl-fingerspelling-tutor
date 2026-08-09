import { useEffect, useMemo, useRef, useState } from "react";
import { usePredictionEngine } from "../hooks/usePredictionEngine";
import { ALPHABET, type Letter } from "../ml/constants";

interface ChallengeProps {
    onBack: () => void;
}

const ROUND_LENGTH = 10;
/** Same auto-advance delay Practice uses for a correct, stable match. */
const AUTO_ADVANCE_DELAY_MS = 1200;
/** How long a WRONG smoothed prediction must hold stable before it's
 * "locked in" as the single attempt for this letter. Matches the correct
 * delay so a hand still mid-transition into the right shape isn't punished
 * for passing through a wrong shape on the way there. */
const WRONG_LOCK_DELAY_MS = 1200;
/** How long the "✗ Wrong" state is shown before auto-advancing, once locked in. */
const WRONG_FLASH_MS = 900;

interface RoundResult {
    letter: Letter;
    correct: boolean;
}

/** Fisher-Yates shuffle, then take the first n — avoids the bias of
 * naive `sort(() => Math.random() - 0.5)` and guarantees no duplicate
 * letters within a single round. */
function randomLetters(n: number): Letter[] {
    const pool = [...ALPHABET];
    for (let i = pool.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    return pool.slice(0, n);
}

function Challenge({ onBack }: ChallengeProps) {
    const [sequence, setSequence] = useState<Letter[]>(() => randomLetters(ROUND_LENGTH));
    const [roundIndex, setRoundIndex] = useState(0);
    const [results, setResults] = useState<RoundResult[]>([]);
    const [streak, setStreak] = useState(0);
    const [bestStreak, setBestStreak] = useState(0);
    const [finished, setFinished] = useState(false);

    const targetLetter: Letter | undefined = sequence[roundIndex];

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
    const wrongLockTimeoutRef = useRef<number | null>(null);
    const wrongFlashTimeoutRef = useRef<number | null>(null);
    const [wrongLocked, setWrongLocked] = useState(false);

    const isCorrect = !finished && smoothedPrediction?.label === targetLetter;
    // A stable (smoothed, non-stuck) read that does NOT match the target —
    // the candidate for "wrong", pending its own dwell period below.
    const isWrongCandidate =
        !finished &&
        !!smoothedPrediction &&
        !isStuck &&
        smoothedPrediction.label !== targetLetter;

    function clearAdvanceTimeout() {
        if (advanceTimeoutRef.current !== null) {
            clearTimeout(advanceTimeoutRef.current);
            advanceTimeoutRef.current = null;
        }
    }

    function clearWrongTimeouts() {
        if (wrongLockTimeoutRef.current !== null) {
            clearTimeout(wrongLockTimeoutRef.current);
            wrongLockTimeoutRef.current = null;
        }
        if (wrongFlashTimeoutRef.current !== null) {
            clearTimeout(wrongFlashTimeoutRef.current);
            wrongFlashTimeoutRef.current = null;
        }
        setWrongLocked(false);
    }

    function recordAndAdvance(correct: boolean) {
        if (!targetLetter) return;
        clearAdvanceTimeout();
        clearWrongTimeouts();

        setResults((prev) => [...prev, { letter: targetLetter, correct }]);

        setStreak((prevStreak) => {
            const nextStreak = correct ? prevStreak + 1 : 0;
            setBestStreak((prevBest) => Math.max(prevBest, nextStreak));
            return nextStreak;
        });

        const nextIndex = roundIndex + 1;
        if (nextIndex >= sequence.length) {
            setFinished(true);
        } else {
            setRoundIndex(nextIndex);
            resetSmoother();
        }
    }

    // Auto-advance shortly after a correct, stable match — same pattern as
    // Practice Mode. No manual "skip" here by design: Challenge is a timed
    // read of accuracy, not free browsing.
    useEffect(() => {
        if (!isCorrect) return;
        advanceTimeoutRef.current = window.setTimeout(() => {
            recordAndAdvance(true);
        }, AUTO_ADVANCE_DELAY_MS);
        return clearAdvanceTimeout;
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [isCorrect]);

    // Single-attempt wrong path: a stable wrong read must hold for
    // WRONG_LOCK_DELAY_MS (same dwell as correct, so passing through a wrong
    // shape mid-formation isn't punished). Once locked in, flash "✗ Wrong"
    // for WRONG_FLASH_MS, then record incorrect and advance — no more
    // retries for this letter.
    useEffect(() => {
        if (!isWrongCandidate) return;
        wrongLockTimeoutRef.current = window.setTimeout(() => {
            setWrongLocked(true);
            wrongFlashTimeoutRef.current = window.setTimeout(() => {
                recordAndAdvance(false);
            }, WRONG_FLASH_MS);
        }, WRONG_LOCK_DELAY_MS);
        return () => {
            if (wrongLockTimeoutRef.current !== null) {
                clearTimeout(wrongLockTimeoutRef.current);
                wrongLockTimeoutRef.current = null;
            }
        };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [isWrongCandidate]);

    function restart() {
        clearAdvanceTimeout();
        clearWrongTimeouts();
        setSequence(randomLetters(ROUND_LENGTH));
        setRoundIndex(0);
        setResults([]);
        setStreak(0);
        setBestStreak(0);
        setFinished(false);
        resetSmoother();
    }

    const score = useMemo(() => results.filter((r) => r.correct).length, [results]);
    const cameraReady = modelStatus === "ready";

    let feedbackState: "watching" | "correct" | "retry" | "wrong" = "watching";
    if (isCorrect) feedbackState = "correct";
    else if (wrongLocked) feedbackState = "wrong";
    else if (smoothedPrediction) feedbackState = "retry";

    if (finished) {
        return (
            <main className="challenge-page">
                <div className="challenge-header">
                    <button className="back-btn" onClick={onBack}>
                        ← Back
                    </button>
                    <h1>Results</h1>
                </div>

                <div className="results-summary">
                    <div className="results-score">
                        <span className="results-score__value">
                            {score}/{ROUND_LENGTH}
                        </span>
                        <span className="results-score__label">correct</span>
                    </div>
                    <div className="results-streak">
                        <span className="results-streak__value">{bestStreak}</span>
                        <span className="results-streak__label">best streak</span>
                    </div>
                </div>

                <div className="results-breakdown">
                    {results.map((r, i) => (
                        <span
                            key={`${r.letter}-${i}`}
                            className={`results-chip${r.correct ? " results-chip--correct" : " results-chip--wrong"}`}
                        >
                            {r.letter}
                        </span>
                    ))}
                </div>

                <div className="results-actions">
                    <button className="results-actions__primary" onClick={restart}>
                        Play Again
                    </button>
                    <button className="results-actions__secondary" onClick={onBack}>
                        Back to Menu
                    </button>
                </div>
            </main>
        );
    }

    return (
        <main className="challenge-page">
            <div className="challenge-header">
                <button className="back-btn" onClick={onBack}>
                    ← Back
                </button>
                <h1>Challenge</h1>
            </div>

            <div className="challenge-stats">
                <span className="challenge-stat">
                    Letter {roundIndex + 1}/{ROUND_LENGTH}
                </span>
                <span className="challenge-stat">Score {score}</span>
                <span className="challenge-stat">Streak {streak}</span>
            </div>

            <div className="practice-target">
                <span className="practice-target__label">Sign this letter</span>
                <span className="practice-target__letter">{targetLetter}</span>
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
                    {feedbackState === "wrong" && <>✗ Wrong — {targetLetter} was the target</>}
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
        </main>
    );
}

export default Challenge;
