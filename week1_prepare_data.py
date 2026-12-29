# Week 1: prepare data for the voice command app (run in Google Colab)
import pathlib
import tarfile

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

WORDS = ["yes", "no", "go", "stop"]
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"

# 1. Download and unpack (about 2.3 GB, takes a few minutes)
data_dir = pathlib.Path("speech_commands")
if not (data_dir / "testing_list.txt").exists():
    archive = tf.keras.utils.get_file("speech_commands.tar.gz", URL)
    with tarfile.open(archive) as tar:
        tar.extractall(data_dir)

# 2. The dataset's own lists keep the same speaker out of both train and test
val_files = set((data_dir / "validation_list.txt").read_text().split())
test_files = set((data_dir / "testing_list.txt").read_text().split())


def spectrogram(path):
    """Turn a 1-second wav file into a 'picture' of the sound."""
    audio, _ = tf.audio.decode_wav(
        tf.io.read_file(str(path)), desired_channels=1, desired_samples=16000
    )
    audio = tf.squeeze(audio, axis=-1)
    spec = tf.abs(tf.signal.stft(audio, frame_length=255, frame_step=128))
    return spec.numpy()[..., np.newaxis]


# 3. Convert every file and sort it into train / validation / test
splits = {name: ([], []) for name in ("train", "val", "test")}
for label, word in enumerate(WORDS):
    files = sorted((data_dir / word).glob("*.wav"))
    print(f"{word}: {len(files)} files")
    for f in files:
        key = f"{word}/{f.name}"
        split = "val" if key in val_files else "test" if key in test_files else "train"
        splits[split][0].append(spectrogram(f))
        splits[split][1].append(label)

# 4. Save for week 2
arrays = {}
for name, (x, y) in splits.items():
    arrays[f"x_{name}"] = np.array(x, dtype=np.float32)
    arrays[f"y_{name}"] = np.array(y)
    print(name, arrays[f"x_{name}"].shape)
np.savez_compressed("voice_data.npz", words=np.array(WORDS), **arrays)

# 5. Look at one example of each word
fig, axes = plt.subplots(1, len(WORDS), figsize=(14, 3))
for label, (ax, word) in enumerate(zip(axes, WORDS)):
    example = arrays["x_train"][arrays["y_train"] == label][0, :, :, 0]
    ax.imshow(np.log(example.T + 1e-6), aspect="auto", origin="lower")
    ax.set_title(word)
plt.tight_layout()
plt.savefig("spectrograms.png")
plt.show()
