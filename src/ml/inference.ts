/**
 * Temporal smoothing per BUILDING_GUIDE spec: majority vote over the last
 * 8 per-frame predictions, accepted only once the same label has appeared
 * with confidence >= 0.75 on at least 5 of those 8 frames. This filters
 * out single-frame flicker/misreads before the app treats a letter as
 * "recognized."
 */

const WINDOW_SIZE = 8;
const REQUIRED_COUNT = 5;
const CONFIDENCE_THRESHOLD = 0.75;

interface FramePrediction {
    label: string;
    confidence: number;
}

export interface SmoothedPrediction {
    label: string;
    confidence: number; // average confidence of the qualifying frames
}

export class TemporalSmoother {
    private buffer: FramePrediction[] = [];

    push(label: string, confidence: number) {
        this.buffer.push({ label, confidence });
        if (this.buffer.length > WINDOW_SIZE) {
            this.buffer.shift();
        }
    }

    /**
     * Returns the smoothed prediction once the window is full and a label
     * clears the 5-of-8-at-confidence-0.75 bar, otherwise null (not
     * confident/stable enough yet).
     */
    getSmoothedPrediction(): SmoothedPrediction | null {
        if (this.buffer.length < WINDOW_SIZE) return null;

        const tally = new Map<string, { count: number; confidenceSum: number }>();
        for (const { label, confidence } of this.buffer) {
            if (confidence < CONFIDENCE_THRESHOLD) continue;
            const entry = tally.get(label) ?? { count: 0, confidenceSum: 0 };
            entry.count += 1;
            entry.confidenceSum += confidence;
            tally.set(label, entry);
        }

        let bestLabel: string | null = null;
        let bestCount = 0;
        let bestConfidenceSum = 0;
        for (const [label, { count, confidenceSum }] of tally) {
            if (count > bestCount) {
                bestLabel = label;
                bestCount = count;
                bestConfidenceSum = confidenceSum;
            }
        }

        if (bestLabel && bestCount >= REQUIRED_COUNT) {
            return { label: bestLabel, confidence: bestConfidenceSum / bestCount };
        }
        return null;
    }

    reset() {
        this.buffer = [];
    }
}