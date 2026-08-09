interface ModeSelectProps {
    onSelectPractice: () => void;
    onSelectChallenge: () => void;
    onBack: () => void;
}

function CompassIcon() {
    return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="10" />
            <path d="m14.5 9.5-1.8 5-5 1.8 1.8-5 5-1.8Z" strokeLinejoin="round" />
        </svg>
    );
}

function StopwatchIcon() {
    return (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="13" r="8" />
            <path d="M12 9v4l3 2M9 2h6M12 2v3" strokeLinecap="round" />
        </svg>
    );
}

function ModeSelect({ onSelectPractice, onSelectChallenge, onBack }: ModeSelectProps) {
    return (
        <main className="mode-select-screen">
            <button className="back-btn" onClick={onBack}>
                ← Back
            </button>

            <h1>Choose a mode</h1>
            <p className="mode-select-sub">
                Both use your camera and the same live feedback — pick based on
                whether you want to browse freely or test yourself.
            </p>

            <div className="mode-card-grid">
                <button className="mode-card" onClick={onSelectPractice}>
                    <div className="mode-card__icon">
                        <CompassIcon />
                    </div>
                    <span className="mode-card__title">Practice</span>
                    <span className="mode-card__desc">
                        Browse the alphabet at your own pace. Live feedback on every
                        letter, with a handshape hint if you get stuck.
                    </span>
                </button>

                <button className="mode-card" onClick={onSelectChallenge}>
                    <div className="mode-card__icon">
                        <StopwatchIcon />
                    </div>
                    <span className="mode-card__title">Challenge</span>
                    <span className="mode-card__desc">
                        10 random letters, one attempt each. See your score and best
                        streak at the end.
                    </span>
                </button>
            </div>
        </main>
    );
}

export default ModeSelect;
