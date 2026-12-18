# Human Activity Recognition from Video Using Deep Learning

An R(2+1)D-18 approach on the UCF101 dataset.

A pretrained R(2+1)D-18 network (Kinetics-400 weights) is fine-tuned to classify 101 human activities from video clips. It is evaluated on unseen test groups using a group-based split.

## Results

Evaluated on 3,783 test videos (groups g01–g07).

| Metric | Value |
|---|---:|
| Top-1 accuracy (10-view test-time augmentation) | 91.01% |
| Top-1 accuracy (single centre crop) | 90.38% |
| Top-3 / Top-5 accuracy | 97.04% / 97.99% |
| Balanced accuracy | 90.81% |
| Macro precision / recall / F1 | 91.11% / 90.81% / 90.61% |
| Weighted F1-score | 90.84% |
| Cohen's kappa / MCC | 0.9092 / 0.9093 |
| Test cross-entropy loss | 0.4325 |
| ROC-AUC (micro / macro) | 0.9989 / 0.9988 |

Best validation accuracy was 90.28% (epoch 10). The checkpoint was selected on the validation set, and the test set was not used for any training decision.

![Training curves](results/training_curves.png)

## Method

- **Data:** UCF101 (13,320 AVI clips, 101 classes), split by video group: train g11–g25 (7,912), validation g08–g10 (1,625), test g01–g07 (3,783).
- **Preprocessing:** 16 uniformly sampled frames per clip, resized to 128 × 171, cropped to 112 × 112, normalised per channel.
- **Augmentation (training only):** random crop, horizontal flip, brightness adjustment.
- **Model:** Torchvision `r2plus1d_18` with Kinetics-400 weights. The classifier is replaced with dropout (0.3) and a 101-unit linear layer.
- **Training:** 10 epochs, batch size 16, AdamW (weight decay 0.01), OneCycleLR (peak learning rate 2e-4 for the backbone, 2e-3 for the new head), label smoothing 0.05, gradient clipping 5.0, mixed precision, seed 42.
- **Evaluation:** 10-view test-time augmentation (five crops, each with and without horizontal flip), with probabilities averaged.
- **Inference:** folder-based prediction using windows of about 3 seconds with averaged probabilities. Supported formats: AVI, MP4, MOV, MKV, MPG, MPEG, WEBM.

## Repository contents

| Path | Description |
|---|---|
| `notebook/` | Colab notebook containing the full pipeline |
| `results/` | Training curves, confusion matrix, ROC curve, per-class classification report |
| `requirements.txt` | Python dependencies (versions not pinned) |

## How to run

1. Open the notebook in Google Colab and select a GPU runtime.
2. Run the cells in order. The notebook downloads the dataset from Hugging Face (`quchenyuan/UCF101-ZIP`), caches the frames, trains the model and evaluates it.
3. To predict on your own videos, place them in a folder and run the prediction cell.

Model checkpoint: not included. Run the notebook to reproduce it (about 10 epochs on a Colab GPU).

## Limitations

- RGB frames only; optical flow, pose estimation and Transformer models are not used.
- Recognises only the 101 UCF101 categories.
- One model and one random seed, with no comparison against other architectures.
- Training accuracy (about 99.96%) is roughly 10 points above validation accuracy, indicating mild overfitting.
- Real-time performance was not measured.
- The 20-video folder demonstration used videos from the test set and is not an independent test.

## Acknowledgements and AI use

UCF101 is not included in this repository. It belongs to its original authors and is available from the source cited below. The pretrained Kinetics-400 weights are provided through Torchvision.

Code was developed with the assistance of an AI tool and was reviewed, run and validated by the author.

## References

1. K. Soomro, A. R. Zamir and M. Shah, "UCF101: A dataset of 101 human actions classes from videos in the wild," Center for Research in Computer Vision, University of Central Florida, Tech. Rep. CRCV-TR-12-01, 2012.
2. D. Tran, H. Wang, L. Torresani, J. Ray, Y. LeCun and M. Paluri, "A closer look at spatiotemporal convolutions for action recognition," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 6450–6459.
3. W. Kay et al., "The Kinetics human action video dataset," arXiv:1705.06950, 2017.

## Course Information

This project was developed as the lab final project for **Artificial Intelligence Sessional (CCE-4804)**.
