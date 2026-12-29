# Voice Command App

A small speech recognition app that understands four words: **yes, no, go** and **stop**. A CNN reads the spectrogram (a picture of the sound) and predicts the word.

## How it works

1. Take a 1-second clip of audio at 16 kHz
2. Convert it into a spectrogram
3. A CNN predicts which of the four words was spoken
4. The app shows the action and the confidence. Below 70% it says "Not sure"

## Results

Test accuracy: **92.2%** on 1,637 recordings from the dataset's test list, which keeps speakers separate from training.

![Confusion matrix](confusion_matrix.png)

"yes" and "stop" work best. Most mistakes are between "no" and "go", which share the same vowel sound.

## Dataset

[Google Speech Commands v0.02](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz)

## Files

| File | Purpose |
|---|---|
| `week1_prepare_data.py` | Download the data and make spectrograms |
| `week2_train_model.py` | Train and test the CNN |
| `week3_test_my_voice.py` | Test with your own voice |
| `week4_app.py` | Web app made with Gradio |

## How to run

Use Google Colab (a GPU makes training faster). Run the files in order, in the same session: week 1, week 2, then week 4. Week 3 is optional. The app prints a `gradio.live` link.

Tools: Python, TensorFlow, NumPy, SciPy, Matplotlib, Gradio

## Limitations and future work

- Knows only four words, and has no "background noise" or "unknown word" class
- Real microphones and noisy rooms can reduce accuracy
- Next: add noise during training and support more words
