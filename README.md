# Traffic sign recognition on GTSRB: CNN vs. transfer learning

Course project for **Neural Networks & Deep Learning** (ESILV, A4, 2026).
We classify 10 classes of German traffic signs ([GTSRB](https://benchmark.ini.rub.de/gtsrb_news.html)) with Keras and compare a baseline CNN, a regularized CNN and transfer learning with DenseNet121.

Everything is in one notebook: [`gtsrb_project_minimal.ipynb`](gtsrb_project_minimal.ipynb) (outputs included, so you can read the results without running anything).

## Results

Best model of each training, reloaded from disk and evaluated on the **official GTSRB test set** (5,790 images), never used for training or early stopping. Ranked by test macro F1.

| # | Model | Params | Params / train image | Train acc | Val acc | Test acc | **Test macro F1** |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | Regularized CNN | 158,122 | 11.2 | 1.0000 | 0.9977 | 0.9910 | **0.9907** |
| 1 | Lab 4 CNN (baseline) | 840,010 | 59.7 | 0.9999 | 0.9703 | 0.9610 | 0.9587 |
| 4 | DenseNet121, fine-tuned | 7,083,010 | 503.4 | 0.9984 | 0.8520 | 0.8525 | 0.8532 |
| 3 | DenseNet121, frozen | 7,083,010 | 503.4 | 0.9459 | 0.7537 | 0.7706 | 0.7717 |

![Ranking](results/figures/ranking.png)

**What we take from it**

- **Regularization beats size.** The baseline overfits: its validation loss is lowest at epoch 11, then rises while the training accuracy goes to 100%. The regularized CNN (BatchNorm, dropout, global average pooling, light augmentation) has 5x fewer parameters and is about 3 points better in macro F1.
- **Transfer learning did not help here.** Signs are tiny (about 30-50 px) and are upscaled to 96x96, which is very different from ImageNet photos, and the DenseNet cut we use ends on a coarse 3x3 feature map, so fine details such as digits are probably lost (a hypothesis, not tested). Fine-tuning the last 80 layers still gains about 8 F1 points over the frozen backbone.
- **Where the best model fails.** 52 of 5,790 test images are misclassified, mostly Speed 120 predicted as Speed 80 (23 images), Speed 60 as Speed 80 (9) and Speed 70 as Speed 50 (5). The most confident errors are very dark, blurry or overexposed images where the digits are hard to read, even for a person.

![Confusion matrix](results/figures/confusion_matrix.png)

![Most confident errors](results/figures/examples_errors.png)

*Note on variance:* these numbers come from one training run per model. A second run on Google Colab (same code) gave 0.988 / 0.950 / 0.862 / 0.772 macro F1 for the four models in the same order, so differences of one or two points are noise, but the ranking is the same.

## Dataset

[GTSRB](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) restricted to **10 classes**: speed limits 30, 50, 60, 70, 80, 100, 120 km/h, priority road, yield and stop. The speed limits look alike on purpose, which makes the task harder.

- 17,610 training images and 5,790 test images (official split).
- The classes are imbalanced (stop has the fewest images), so we report macro F1 next to accuracy.
- Each physical sign appears in about 30 near-identical frames (a "track"). A random train/validation split would leak frames of the same sign into both sets, so we split **by track** with `GroupShuffleSplit`: 14,070 train / 3,540 validation images.

![Class distribution](results/figures/class_distribution.png)

![Samples](results/figures/sample_images.png)

## The four trainings

All trainings use Adam, batch size 64, up to 200 epochs with early stopping on the **validation loss** (patience 10, best weights restored), `ReduceLROnPlateau` (factor 0.5) and a checkpoint on the best validation loss. Seed 98.

| # | Model | Idea |
|---|---|---|
| 1 | Lab 4 CNN | Conv32 - Pool - Conv64 - Pool - Flatten - Dense128 - softmax, 48x48 input. No regularization, it is the reference point. |
| 2 | Regularized CNN | 3 conv blocks with BatchNorm and dropout, global average pooling instead of Flatten, light augmentation (small rotation, shift, zoom, contrast, brightness; no flip because it would turn left into right). |
| 3 | DenseNet121, frozen | ImageNet weights, cut at `conv5_block16_concat`, new head, 96x96 input with ImageNet normalization. Only the head (45,506 parameters) is trained. |
| 4 | DenseNet121, fine-tuned | Starts from training 3, unfreezes the last 80 layers of the backbone (BatchNorm layers stay frozen), learning rate 10x smaller (1e-4). |

Training curves are in [`results/figures`](results/figures).

## Repository structure

```
.
├── gtsrb_project_minimal.ipynb   # the whole project (code, explanations, outputs)
├── requirements.txt
├── models/
│   └── 2_regularized_cnn_best_model.keras   # best model (the other ones are 10-43 MB, the notebook recreates them)
└── results/
    ├── results.csv               # ranking table
    ├── histories/                # loss and accuracy of every epoch, per training (json)
    └── figures/                  # plots used in this README
```

## How to run

1. Install the requirements (Python 3.10+; a GPU makes trainings 3 and 4 much faster):
   ```bash
   pip install -r requirements.txt
   ```
2. Download the [dataset from Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) and unzip it into a folder named `gtsrb/` next to the notebook. It must contain `Train/`, `Test/`, `Train.csv` and `Test.csv`. On Google Colab, uncomment the `kagglehub` lines at the top of the notebook instead.
3. Run the notebook from top to bottom. Training 4 reloads the best model saved by training 3, so keep the order.

The notebook writes `*_best_model.keras`, `*_history.json` and `results.csv` next to itself (git-ignored). To reuse the best model without retraining:

```python
from tensorflow import keras
model = keras.models.load_model("models/2_regularized_cnn_best_model.keras")
```
