/**
 * The reference chart image, in its own light "paper" card so it reads
 * correctly against the app's dark theme instead of fighting it. Shared
 * between the full Reference page (linked from Home) and the in-Practice
 * modal, so there's exactly one place this markup lives.
 *
 * Image is public domain (wpclipart.com, ASL fingerspelling alphabet — no
 * attribution required, kept here as a courtesy). Uses the standard ASL
 * chart, consistent with the scope note already in README.md.
 */
function SignChartCard() {
    return (
        <>
            <div className="reference-card">
                <img
                    src="/reference/asl-fingerspelling-chart.jpg"
                    alt="ASL fingerspelling alphabet reference chart, showing the handshape for each letter A through Z"
                    loading="lazy"
                />
            </div>
            <p className="reference-credit">Public domain chart via wpclipart.com</p>
        </>
    );
}

export default SignChartCard;
