"""E8 temperature calibration and consecutive-window smoothing utilities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


def temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    probabilities = np.clip(probabilities.astype(np.float64), 1e-7, 1.0)
    logits = np.log(probabilities)
    logits /= float(temperature)
    logits -= np.max(logits, axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / np.sum(scaled, axis=1, keepdims=True)


def fit_temperature(log_probs: np.ndarray, labels: np.ndarray) -> float:
    temperature = tf.Variable(1.0, dtype=tf.float32)
    logits = tf.constant(np.log(np.clip(log_probs, 1e-7, 1.0)), dtype=tf.float32)
    labels_tf = tf.constant(labels, dtype=tf.int32)
    optimizer = tf.keras.optimizers.Adam(1e-2)
    for _ in range(300):
        with tf.GradientTape() as tape:
            scaled = logits / tf.maximum(temperature, 1e-3)
            loss = tf.keras.losses.sparse_categorical_crossentropy(labels_tf, tf.nn.softmax(scaled))
            loss = tf.reduce_mean(loss)
        grads = tape.gradient(loss, [temperature])
        if grads[0] is None:
            break
        optimizer.apply_gradients(zip(grads, [temperature]))
    return float(max(temperature.numpy(), 1e-3))


def k_of_n_alert(alert_probabilities: np.ndarray, threshold: float, k: int, n: int) -> np.ndarray:
    """Emit an alert once k of the most recent n windows pass the threshold."""
    window_alerts = alert_probabilities >= threshold
    output = np.zeros(len(window_alerts), dtype=bool)
    for i in range(len(window_alerts)):
        start = max(0, i - n + 1)
        output[i] = int(np.sum(window_alerts[start:i + 1])) >= k
    return output


def choose_k_n(probabilities: np.ndarray, labels: np.ndarray, threshold: float, max_n: int = 5):
    """Choose k/n on validation probabilities only."""
    best = (1, 1)
    best_score = -1e9
    for n in range(1, max_n + 1):
        for k in range(1, n + 1):
            alerts = k_of_n_alert(probabilities, threshold, k, n)
            distress = labels == 0
            normal = labels == 2
            recall = float(np.sum(alerts & distress) / max(np.sum(distress), 1))
            far = float(np.sum(alerts & normal) / max(np.sum(normal), 1))
            score = recall - 0.5 * far
            if score > best_score:
                best_score = score
                best = (k, n)
    return best


def main():
    print("E8 calibration utilities ready; fitted only from validation probabilities.")


if __name__ == "__main__":
    main()
