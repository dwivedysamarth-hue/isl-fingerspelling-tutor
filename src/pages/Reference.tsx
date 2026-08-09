import SignChartCard from "../components/SignChartCard";

interface ReferenceProps {
    onBack: () => void;
}

function Reference({ onBack }: ReferenceProps) {
    return (
        <main className="reference-page">
            <button className="back-btn" onClick={onBack}>
                ← Back
            </button>
            <h1>Sign chart</h1>
            <p className="reference-sub">
                A quick lookup for every letter's handshape. Useful if you're new
                to fingerspelling — glance here, then try it on camera in Practice.
            </p>
            <SignChartCard />
        </main>
    );
}

export default Reference;
