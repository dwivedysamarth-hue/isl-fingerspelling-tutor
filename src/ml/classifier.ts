import * as tf from "@tensorflow/tfjs";

/**
 * Loads the trained TF.js Layers model + its label order exactly once,
 * caching the promise so repeated calls (e.g. from React effects that
 * re-run) don't reload the model from the network multiple times.
 */

const MODEL_URL = "/models/classifier/model.json";
const LABELS_URL = "/models/classifier/labels.json";

let modelPromise: Promise<tf.LayersModel> | null = null;
let labelsPromise: Promise<string[]> | null = null;

export function loadClassifier(): Promise<[tf.LayersModel, string[]]> {
    if (!modelPromise) {
        modelPromise = tf.loadLayersModel(MODEL_URL);
    }
    if (!labelsPromise) {
        labelsPromise = fetch(LABELS_URL).then((res) => {
            if (!res.ok) throw new Error(`Failed to load ${LABELS_URL}: ${res.status}`);
            return res.json();
        });
    }
    return Promise.all([modelPromise, labelsPromise]);
}

export interface Prediction {
    label: string;
    confidence: number;
}

/**
 * Runs one 63-length normalized feature vector through the model and
 * returns the top predicted letter + its softmax confidence.
 */
export async function predict(features: Float32Array): Promise<Prediction> {
    const [model, labels] = await loadClassifier();

    return tf.tidy(() => {
        const input = tf.tensor2d(features, [1, features.length]);
        const output = model.predict(input) as tf.Tensor;
        const data = output.dataSync();

        let maxIdx = 0;
        for (let i = 1; i < data.length; i++) {
            if (data[i] > data[maxIdx]) maxIdx = i;
        }

        return { label: labels[maxIdx], confidence: data[maxIdx] };
    });
}