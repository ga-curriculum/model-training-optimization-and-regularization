# Model Training, Optimization, and Regularization

**Session Time:** 120 minutes

---

## Table of Contents

1. The Bias-Variance Tradeoff: Understanding Model Health
2. Advanced Regularization Techniques: Dropout & Batch Normalization
3. Hyperparameter Tuning & Cross-Validation
4. Lab: The Optimization Challenge
5. Wrap-Up and Reflection
6. Resources

---

## Module Overview

Strengthen your deep learning skills by exploring techniques to improve model performance and reliability. You’ll apply regularization methods like dropout, batch normalization, and early stopping, experiment with hyperparameter tuning and cross-validation, and evaluate strategies to balance overfitting and underfitting.

---

## Learning Objectives

By the end of this module, participants will be able to:

1. **Evaluate** training strategies by diagnosing overfitting versus underfitting using loss curves and the bias-variance tradeoff framework.
2. **Apply** advanced regularization techniques—specifically **Dropout**, **Batch Normalization**, and **Early Stopping**—within PyTorch architectures to prevent model memorization.
3. **Perform** rigorous model validation using **K-Fold Cross-Validation** and systematic **Hyperparameter Tuning** to identify optimal configuration sets.

---

## Session Breakdown

| Segment | Topic | Duration (minutes) |
| :--- | :--- | :--- |
| 1 | Diagnosing Model Health: Overfitting vs. Underfitting | 20 |
| 2 | Regularization Toolkit: Dropout, Batch Norm, Early Stopping | 40 |
| 3 | Optimization Strategies: Tuning & Cross-Validation | 20 |
| 4 | Lab: The Optimization Challenge | 30 |
| 5 | Wrap-Up and Reflection | 10 |

---

## 1. Diagnosing Model Health: Overfitting vs. Underfitting (20 min)

Before optimizing, we must diagnose. A model isn't just "bad"; it usually suffers from one of two specific pathologies: **Underfitting** (High Bias) or **Overfitting** (High Variance).

### Visualizing the Problem

We use training and validation loss curves to diagnose the issue.

```mermaid
graph TD
    A[Start Training] --> B{Check Loss Curves}
    B -->|High Train Loss & High Val Loss| C[Underfitting]
    B -->|Low Train Loss & High Val Loss| D[Overfitting]
    B -->|Low Train Loss & Low Val Loss| E[Good Fit]
    
    C --> F[Solution: Increase Model Complexity]
    D --> G[Solution: Add Regularization / More Data]
````

### The Loss Curve Signature

  * **Underfitting:** The model is too simple to capture the underlying pattern. Both training and validation errors are high.
  * **Overfitting:** The model has memorized the training noise rather than the signal. Training error is near zero, but validation error skyrockets (the "U-shape" curve).

-----

## 2\. Regularization Toolkit (40 min)

Regularization is the set of strategies designed specifically to reduce overfitting by constraining the model's capacity.

### A. Dropout

Dropout randomly "zeros out" a percentage of neurons during training. This forces the network to learn redundant representations and prevents reliance on any single neuron.

```mermaid
graph LR
    subgraph Standard Network
    A[Input] --> H1[Hidden 1]
    A --> H2[Hidden 2]
    A --> H3[Hidden 3]
    H1 --> O[Output]
    H2 --> O
    H3 --> O
    end

    subgraph With Dropout
    AA[Input] --> HH1[Hidden 1]
    AA --> HH2[X - Dropped]
    AA --> HH3[Hidden 3]
    HH1 --> OO[Output]
    HH3 --> OO
    end
    
    style HH2 fill:#ffcccc,stroke:#ff0000
```

**PyTorch Implementation:**

```python
import torch.nn as nn

class RegularizedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        # Dropout is typically placed AFTER the activation
        self.dropout = nn.Dropout(p=0.5) # 50% probability of zeroing a neuron
        self.fc2 = nn.Linear(256, 10)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x) # Active during train(), inactive during eval()
        x = self.fc2(x)
        return x
```

### B. Batch Normalization

Batch Norm standardizes the inputs to a layer for each mini-batch. It stabilizes learning and significantly speeds up convergence.

**Key Mechanic:** It learns two parameters per feature: Scale ($\gamma$) and Shift ($\beta$), allowing the network to undo the normalization if necessary.

```python
# Batch Norm is typically placed BEFORE the activation
self.fc1 = nn.Linear(784, 256)
self.bn1 = nn.BatchNorm1d(256) # 1d for linear layers, 2d for images

def forward(self, x):
    x = self.fc1(x)
    x = self.bn1(x)
    x = torch.relu(x) # Activation comes after BN
    return x
```

### C. Early Stopping

Why train for 100 epochs if the best validation loss occurred at epoch 40? Early stopping monitors validation loss and halts training when it stops improving.

```python
class EarlyStopper:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.counter = 0
        self.best_loss = float('inf')

    def early_stop(self, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
        elif val_loss > (self.best_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False
```

-----

## 3\. Optimization Strategies: Tuning & Cross-Validation (20 min)

### Hyperparameter Tuning

The "magic numbers" (Learning Rate, Batch Size, Dropout Rate) govern performance.

1.  **Grid Search:** Exhaustively trying every combination (computationally expensive).
2.  **Random Search:** Randomly sampling combinations (often more efficient).

### K-Fold Cross-Validation

When data is scarce, a single Train/Test split might be biased. K-Fold splits data into $K$ subsets and rotates the validation set $K$ times.

```mermaid
sequenceDiagram
    participant D as Full Dataset
    participant F1 as Fold 1
    participant F2 as Fold 2
    participant F3 as Fold 3
    
    D->>F1: Train on B+C, Validate on A
    D->>F2: Train on A+C, Validate on B
    D->>F3: Train on A+B, Validate on C
    Note right of F3: Final Score = Average(F1, F2, F3)
```

**PyTorch Pseudo-code:**

```python
from sklearn.model_selection import KFold

kfold = KFold(n_splits=5, shuffle=True)
for fold, (train_ids, val_ids) in enumerate(kfold.split(dataset)):
    # Sample elements using SubSetRandomSampler
    train_subsampler = torch.utils.data.SubsetRandomSampler(train_ids)
    val_subsampler = torch.utils.data.SubsetRandomSampler(val_ids)
    
    # Reset model weights for each fold!
    model = MyModel() 
    # ... Train and record validation accuracy ...
```

-----

## 4\. Review Session: The Optimization Challenge (30 min)

**Objective:** You are given a "broken" model that massively overfits a small dataset. Your goal is to fix it without getting more data.

**Scenario:**

  * **Dataset:** A small subset (10%) of FashionMNIST.
  * **Baseline Model:** A massive fully connected network (2048 neurons -\> 2048 neurons) with no regularization.
  * **Baseline Performance:** Training Acc: \~99%, Validation Acc: \~72%.

**Tasks:**

1.  **Implement Batch Normalization:** Add `nn.BatchNorm1d` layers.
2.  **Implement Dropout:** Add `nn.Dropout(0.5)` layers.
3.  **Tune Learning Rate:** Experiment with `0.1`, `0.01`, and `0.001`.
4.  **Result:** Close the generalization gap. (Target: Validation Acc \> 82%).

-----

## 5\. Wrap-Up and Reflection (10 min)

**Reflection Questions:**

1.  Why does **Dropout** work better on large networks than small ones?
2.  If **Batch Normalization** helps the model learn faster, why might we still use **Dropout** alongside it?
3.  In **Cross-Validation**, why is it critical to reset the model weights between folds?

-----

## 6\. Resources

  * [PyTorch Regularization Tutorial](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
  * [Visualizing Generalization (OpenAI)](https://openai.com/research)
  * [Paper: Batch Normalization: Accelerating Deep Network Training](https://arxiv.org/abs/1502.03167)
