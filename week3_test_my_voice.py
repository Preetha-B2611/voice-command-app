# Week 3: test the model with your own voice (run in the same Colab notebook)
import base64
import subprocess

import numpy as np
import tensorflow as tf
from google.colab import output

model = tf.keras.models.load_model("voice_model.keras")
words = np.load("voice_data.npz")["words"]

# Records 2 seconds from the laptop mic through the browser
RECORD_JS = """
new Promise(async (resolve, reject) => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({audio: true});
    const recorder = new MediaRecorder(stream);
    const chunks = [];
    const message = document.createElement('h2');
    message.textContent = 'Speak now...';
    document.body.appendChild(message);
    recorder.ondataavailable = e => chunks.push(e.data);
    recorder.onstop = () => {
      stream.getTracks().forEach(t => t.stop());
      message.remove();
      const reader = new FileReader();
      reader.onloadend = () => resolve(reader.result);
      reader.readAsDataURL(new Blob(chunks));
    };
    recorder.start();
    setTimeout(() => recorder.stop(), 2000);
  } catch (error) {
    reject(error);
  }
})
"""


def record():
    """Record, convert to 16 kHz mono, and keep the loudest 1 second."""
    data = output.eval_js(RECORD_JS)
    with open("my_voice.webm", "wb") as f:
        f.write(base64.b64decode(data.split(",")[1]))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", "my_voice.webm",
         "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", "my_voice.wav"],
        check=True,
    )
    audio, _ = tf.audio.decode_wav(tf.io.read_file("my_voice.wav"), desired_channels=1)
    audio = audio.numpy()[:, 0]
    audio = np.pad(audio, (0, max(0, 16000 - len(audio))))
    energy = np.cumsum(np.concatenate([[0.0], audio.astype(np.float64) ** 2]))
    start = np.argmax(energy[16000:] - energy[:-16000])
    return audio[start:start + 16000]


def predict(audio):
    spec = tf.abs(tf.signal.stft(audio, frame_length=255, frame_step=128))
    scores = model.predict(spec[tf.newaxis, ..., tf.newaxis], verbose=0)[0]
    best = scores.argmax()
    return words[best], scores[best]


while input("Press Enter to record, or type q to quit: ") != "q":
    word, confidence = predict(record())
    if confidence < 0.7:
        print(f"Not sure (maybe '{word}', {confidence:.0%})")
    else:
        print(f"You said: {word.upper()} ({confidence:.0%})")
