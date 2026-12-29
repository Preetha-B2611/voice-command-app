# App screen for the voice command model (run in the same Colab notebook)
from math import gcd

import gradio as gr
import numpy as np
import tensorflow as tf
from scipy.signal import resample_poly

model = tf.keras.models.load_model("voice_model.keras")
words = [str(w) for w in np.load("voice_data.npz")["words"]]

ACTIONS = {"yes": "✅ Accepted", "no": "❌ Rejected", "go": "🟢 GO", "stop": "🔴 STOP"}


def prepare(sample_rate, audio):
    """Make the mic recording look like the training data: mono, 16 kHz, 1 second."""
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio / np.iinfo(audio.dtype).max
    audio = audio.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        step = gcd(sample_rate, 16000)
        audio = resample_poly(audio, 16000 // step, sample_rate // step).astype(np.float32)
    audio = np.pad(audio, (0, max(0, 16000 - len(audio))))
    energy = np.cumsum(np.concatenate([[0.0], audio.astype(np.float64) ** 2]))
    start = np.argmax(energy[16000:] - energy[:-16000])  # loudest 1 second
    return audio[start:start + 16000]


def recognise(recording):
    if recording is None:
        return "Please record a word first.", {}
    audio = prepare(*recording)
    spec = tf.abs(tf.signal.stft(audio, frame_length=255, frame_step=128))
    scores = model.predict(spec[tf.newaxis, ..., tf.newaxis], verbose=0)[0]
    best = int(scores.argmax())
    result = ACTIONS[words[best]] if scores[best] >= 0.7 else "🤔 Not sure, please try again"
    return result, {w: float(s) for w, s in zip(words, scores)}


with gr.Blocks(title="Voice Command App") as app:
    gr.Markdown("# Voice Command App\nRecord one word: **yes, no, go** or **stop**")
    mic = gr.Audio(sources=["microphone"], type="numpy", label="Your voice")
    result = gr.Textbox(label="Result")
    chart = gr.Label(label="Confidence")
    mic.stop_recording(recognise, inputs=mic, outputs=[result, chart])

app.launch(share=True)
