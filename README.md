# Breast Cancer Classification Using an Artificial Neural Network

## Objective
Build a binary classifier that learns patterns in 30 numerical cell-nucleus measurements to distinguish malignant and benign tumors in the Wisconsin Diagnostic dataset. This is an educational machine learning project, not a clinically validated diagnostic tool.

## Dataset exploration
The dataset is loaded directly from Scikit-learn using `load_breast_cancer()`. There are 569 observations, 30 input features and one target column, with no missing values. The original label mapping is preserved: 0 = malignant (212 records) and 1 = benign (357 records). The first five records and all feature names appear in `outputs/dataset_exploration.txt`.

## Data preprocessing
A stratified 80:20 split with random_state=42 provides 455 training-partition records and 114 held-out test records. StandardScaler is fitted only on the training partition and then applied to the test partition. Keras reserves 91 records (20% of 455) as validation data, leaving 364 for weight updates. The scaler has seen the validation features, but never the held-out test features; to obtain a fully independent validation estimate in a stricter experiment, split validation before fitting the scaler.

## ANN architecture
| Layer | Neurons | Activation | Parameters |
|---|---:|---|---:|
| Input | 30 | — | 0 |
| Dense 1 | 16 | ReLU | 496 |
| Dense 2 | 8 | ReLU | 136 |
| Output | 1 | Sigmoid | 9 |
| **Total** | | | **641** |

The sigmoid output is the estimated probability of the benign label (class 1). A probability of 0.5 or above is classified as benign; otherwise it is classified as malignant.

The model uses Adam, binary crossentropy loss and accuracy as the training metric. It trains for 30 epochs with batch size 16 and validation split 0.20.

## Actual results
The following results were measured in a TensorFlow CPU run with random seed 42.

| Metric | Result |
|---|---:|
| Final training accuracy | 99.18% |
| Final validation accuracy | 98.90% |
| Test accuracy | 94.74% |
| Test loss | 0.095816 |
| Malignant precision | 89.13% |
| Malignant recall | 97.62% |
| Malignant F1-score | 93.18% |

### Confusion matrix
Rows are actual labels and columns are predicted labels.

| Actual / Predicted | Malignant | Benign |
|---|---:|---:|
| Malignant | 41 | 1 |
| Benign | 5 | 67 |

The model correctly classified 108 of 114 test records. It identified 41 of 42 malignant records, missed one malignant record and incorrectly classified five benign records as malignant.

![Confusion matrix](outputs/confusion_matrix.png)

### Classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Malignant | 0.8913 | 0.9762 | 0.9318 | 42 |
| Benign | 0.9853 | 0.9306 | 0.9571 | 72 |
| Macro average | 0.9383 | 0.9534 | 0.9445 | 114 |
| Weighted average | 0.9507 | 0.9474 | 0.9478 | 114 |

### Training performance
![Training and validation accuracy](outputs/training_accuracy.png)

The learning curves improve over the 30 epochs. Final validation accuracy is close to training accuracy, although accuracy on the independent test set is lower. Therefore the high training accuracy should not be interpreted as proof of reliable generalization. The test examples come from one small dataset and one train/test split.

## Conclusion
The requested ANN successfully learns to distinguish both tumor classes with a test accuracy of 94.74% in this run. The malignant recall of 97.62% highlights the model's ability to detect malignant examples in the test set, but its one missed malignant case and five false alarms show that classification errors remain. Real clinical deployment would require further independent validation and clinical assessment. Results can vary by library version and hardware.

## How to run
With a compatible Python environment (tested on Python 3.12):

```bash
pip install -r requirements.txt
python breast_cancer_ann.py
```

The script prints dataset exploration, model summary, epoch logs, test metrics and classification report. It also saves:
- dataset_exploration.txt: all required exploration outputs
- model_architecture.txt: Keras model summary
- evaluation.txt: test metrics, confusion matrix and classification report
- training_history.csv: measured history for all 30 epochs
- test_predictions.csv: predicted probabilities and labels for all 114 test samples
- training_accuracy.png: training/validation graph
- confusion_matrix.png: confusion matrix visualization

All outputs are in the `outputs/` directory.
