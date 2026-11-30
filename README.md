# Arcana: webcam tarot reader driving live visuals

Arcana recognizes the 22 Major Arcana tarot cards and a `no card` state from a webcam. A transfer-learning image classifier, trained in Edge Impulse, runs locally in Python. The result is sent over OSC to TouchDesigner, which shows a visual for each card.

Part of the course project in *Machine Learning for Media Technology*.

## Contents

| File | Description |
|---|---|
| `tarot_osc.py` | Live pipeline: webcam, model, voting, OSC |
| `model.eim` | Trained Edge Impulse model (macOS, x86_64, float32, run through Rosetta) |
| `Dataset card.pdf` | How the data was collected, and its limitations |
| `screenshots/` | Edge Impulse results: training settings, test metrics, live visual example |
| `arcana_TD_node_structure.toe` | TouchDesigner project file showing the node structure without images. |

No photos are included. They show the author's home and face.

## Requirements

- macOS on Apple Silicon (tested), with Rosetta installed
- Python 3.12 or newer (tested with 3.15)
- A webcam

## Setup

Install Rosetta, if it isn't already installed:

```bash
softwareupdate --install-rosetta --agree-to-license
```

Install portaudio, then the Python libraries:

```bash
brew install portaudio
python3 -m pip install edge_impulse_linux python-osc opencv-python pyaudio six
```

Make the model executable, and remove the macOS quarantine flag:

```bash
chmod +x model.eim
xattr -d com.apple.quarantine ./model.eim
```

## Running

From the project folder:

```bash
python3.15 tarot_osc.py
```

Use your own Python version in place of `python3.15`. The script prints the card numbers, then the top three scores for each frame. When a card wins the vote, it prints `>>> switched to ...`.

## How it works

1. OpenCV reads a webcam frame and converts it from BGR to RGB.
2. The frame is resized with **fit longest axis**, the same resize used in training. The whole card is kept, with black padding.
3. The model gives a score for each class. A frame votes for its top class only if the score is at least `0.8`.
4. The last 10 votes are kept. A card becomes active when it has at least 8 of the 10 votes.
5. The card number and confidence are sent by OSC to `127.0.0.1` on port `7000`.

In TouchDesigner, an **OSC In CHOP** on port `7000` receives `/card` (the card index) and `/conf` (the confidence). A **Switch TOP** selects the visual by index. The card numbers are printed when the script starts.

## Model and results

- Edge Impulse transfer learning, MobileNetV2 pretrained on ImageNet
- Input 224×224 RGB, 50 epochs, learning rate 0.0005, data augmentation

| Test set | Trained on | Accuracy (float32 / int8) |
|---|---|---|
| Same session (split) | S1 | 92.0% |
| S2 | S1 | 71.9% |
| S3 | S1, S2 | 76.6% / 77.7% |
| S4 | S1 to S3 | 65.6% / 66.5% |
| S5 (dark lighting) | S1 to S4 | 79.2% / 80.5% |

The demonstrated model is the float32 build (79.2% on S5). Its Apple Silicon build crashes in TensorFlow Lite, so it runs through Rosetta.

Accuracy on the same-session split overstates performance. Only the new-session tests measure generalization. See the report for the full discussion.

## Limitations

- One person, one home, one camera, one deck (a Swedish-language edition).
- Not tested with other decks, screens or other people.

## Credits

- **Edge Impulse** (training and deployment) and its Linux Python SDK
- Sandler et al. (2018), *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, [arXiv:1801.04381](https://arxiv.org/abs/1801.04381)
- Rider-Waite-Smith deck: Pamela Colman Smith (artwork, 1909) and Arthur Edward Waite (design)
- OpenCV, python-osc, TouchDesigner (Derivative)
