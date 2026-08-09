import type { HandLandmarkerResult } from "@mediapipe/tasks-vision";

// Standard 21-point hand connections (MediaPipe hand topology) used only
// to draw skeleton lines between landmarks for visual verification.
export const HAND_CONNECTIONS: [number, number][] = [
    [0, 1], [1, 2], [2, 3], [3, 4], // thumb
    [0, 5], [5, 6], [6, 7], [7, 8], // index
    [5, 9], [9, 10], [10, 11], [11, 12], // middle
    [9, 13], [13, 14], [14, 15], [15, 16], // ring
    [13, 17], [17, 18], [18, 19], [19, 20], // pinky
    [0, 17], // palm base
];

/** Draws the detected hand skeleton(s) onto a canvas sized to match the video. */
export function drawHandResults(
    canvas: HTMLCanvasElement,
    result: HandLandmarkerResult
) {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (const landmarks of result.landmarks) {
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 2;
        for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
            const start = landmarks[startIdx];
            const end = landmarks[endIdx];
            ctx.beginPath();
            ctx.moveTo(start.x * canvas.width, start.y * canvas.height);
            ctx.lineTo(end.x * canvas.width, end.y * canvas.height);
            ctx.stroke();
        }

        ctx.fillStyle = "#facc15";
        for (const point of landmarks) {
            ctx.beginPath();
            ctx.arc(point.x * canvas.width, point.y * canvas.height, 4, 0, 2 * Math.PI);
            ctx.fill();
        }
    }
}