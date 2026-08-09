interface HomeProps {
    onStart: () => void;
    onViewReference: () => void;
}

/**
 * The 21 MediaPipe hand-landmark points (wrist=0 through pinky tip=20) and
 * their standard skeleton connections, laid out in a relaxed open-hand
 * pose. This is the same landmark topology the app actually tracks live —
 * used here as the hero's signature visual instead of a generic gradient,
 * since "your hand becomes 21 tracked points" is the one thing genuinely
 * specific to this product. Deliberately a generic open hand, not any one
 * letter, so it's not making a claim about a specific handshape.
 */
const LANDMARKS: [number, number][] = [
    [150, 270], // 0 wrist
    [115, 250], [90, 220], [72, 195], [58, 172], // thumb
    [118, 190], [112, 145], [108, 110], [105, 80], // index
    [150, 180], [150, 130], [150, 92], [150, 62], // middle
    [182, 185], [186, 138], [189, 100], [191, 72], // ring
    [212, 195], [218, 158], [222, 128], [225, 102], // pinky
];

const CONNECTIONS: [number, number][] = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
];

function HandLandmarkConstellation() {
    return (
        <svg viewBox="0 0 300 300" aria-hidden="true">
            {CONNECTIONS.map(([a, b], i) => {
                const [x1, y1] = LANDMARKS[a];
                const [x2, y2] = LANDMARKS[b];
                return (
                    <line
                        key={i}
                        className="landmark-line"
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                    />
                );
            })}
            {LANDMARKS.map(([x, y], i) => (
                <circle
                    key={i}
                    className="landmark-dot"
                    cx={x}
                    cy={y}
                    r={i === 0 ? 5 : 3.5}
                    style={{ animationDelay: `${(i % 7) * 0.25}s` }}
                />
            ))}
        </svg>
    );
}

function ShieldIcon() {
    return (
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4">
            <path d="M12 2 4 5v6c0 5 3.5 8.5 8 11 4.5-2.5 8-6 8-11V5l-8-3Z" strokeLinejoin="round" />
            <path d="m8.5 12 2.5 2.5L16 9" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
    );
}

function EyeIcon() {
    return (
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" strokeLinejoin="round" />
            <circle cx="12" cy="12" r="3" />
        </svg>
    );
}

function HandIcon() {
    return (
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path
                d="M8 13V5.5a1.5 1.5 0 0 1 3 0V12M11 12V4a1.5 1.5 0 0 1 3 0v8M14 12V5.5a1.5 1.5 0 0 1 3 0V13M17 12.5V8a1.5 1.5 0 0 1 3 0v6c0 3.5-2 7-6.5 7-3 0-4.5-1-6-3l-2.7-4.2c-.5-.8.2-1.8 1.1-1.6.5.1.9.4 1.2.8L8 13"
                strokeLinecap="round"
                strokeLinejoin="round"
            />
        </svg>
    );
}

function BoltIcon() {
    return (
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M13 2 4 14h6l-1 8 9-12h-6l1-8Z" strokeLinejoin="round" strokeLinecap="round" />
        </svg>
    );
}

function Home({ onStart, onViewReference }: HomeProps) {
    return (
        <>
            <nav className="home-nav">
                <div className="home-nav__brand">ISL Fingerspelling Tutor</div>
            </nav>

            <section className="home-hero">
                <div>
                    <div className="home-privacy-chip">
                        <ShieldIcon />
                        Runs entirely on your device
                    </div>

                    <h1 className="home-headline">
                        Learn ISL fingerspelling, <em>taught by your own hands.</em>
                    </h1>

                    <p className="home-lede">
                        Show a letter on your webcam and get feedback the instant you
                        sign it. Your camera never leaves your browser — every frame is
                        read and classified locally, with nothing uploaded anywhere.
                    </p>

                    <div className="home-cta-row">
                        <button className="home-start-btn" onClick={onStart}>
                            Get Started →
                        </button>
                        <button className="home-reference-link" onClick={onViewReference}>
                            View the sign chart
                        </button>
                    </div>
                </div>

                <div className="home-hero-visual">
                    <span className="home-hero-visual__letter">A</span>
                    <HandLandmarkConstellation />
                </div>
            </section>

            <section className="home-steps-section">
                <div className="home-steps-inner">
                    <h2 className="home-steps-heading">How it works</h2>
                    <p className="home-steps-sub">
                        Three steps, repeated for every letter — in Practice at your own
                        pace, or in Challenge against the clock.
                    </p>

                    <div className="home-steps-grid">
                        <div className="home-step">
                            <div className="home-step__icon">
                                <EyeIcon />
                            </div>
                            <h3 className="home-step__title">1. See the target letter</h3>
                            <p className="home-step__desc">
                                A single letter is shown, large and clear, with a short hint
                                if you're not sure of the handshape yet.
                            </p>
                        </div>

                        <div className="home-step">
                            <div className="home-step__icon">
                                <HandIcon />
                            </div>
                            <h3 className="home-step__title">2. Sign it on camera</h3>
                            <p className="home-step__desc">
                                Your hand is tracked live, on-device, using the same 21-point
                                hand model shown in the graphic above.
                            </p>
                        </div>

                        <div className="home-step">
                            <div className="home-step__icon">
                                <BoltIcon />
                            </div>
                            <h3 className="home-step__title">3. Get instant feedback</h3>
                            <p className="home-step__desc">
                                A correct match confirms right away and moves you on — no
                                waiting, no uploading, no accounts.
                            </p>
                        </div>
                    </div>
                </div>
            </section>
        </>
    );
}

export default Home;
