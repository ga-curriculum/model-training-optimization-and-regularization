# Model Training, Optimization, and Regularization

**Session Time:** 120 minutes

---

## Table of Contents

1. Beyond Vanilla Training Loops
2. Deep Dive: Optimization Algorithms (SGD vs. Adam)
3. The Overfitting Problem and Regularization
4. Lab: Building a Professional Training Pipeline with Early Stopping
5. Wrap-Up and Reflection
6. Resources

---

## Learning Objectives

By the end of this module, participants will be able to:

1. **Diagnose** model performance issues (underfitting vs. overfitting) by interpreting training and validation loss curves.
2. **Compare and contrast** advanced optimization algorithms (Momentum, RMSProp, Adam) against standard Stochastic Gradient Descent (SGD).
3. **Implement** regularization techniques in PyTorch, specifically **Dropout** layers and **L2 Weight Decay**, to improve model generalization.
4. **Construct** a robust training loop that includes validation phases, metric tracking, and **Early Stopping** to save optimal model states.

---

## Session Breakdown

| Segment | Topic | Duration (minutes) |
| :--- | :--- | :--- |
| 1 | The Overfitting Problem and Regularization Theories (L1/L2, Dropout) | 25 |
| 2 | Deep Dive: Optimization Algorithms (How Adam works) | 20 |
| 3 | Lab: Building a Professional Training Pipeline | 60 |
| 4 | Wrap-Up and Reflection | 15 |

---

## 1. The Overfitting Problem and Regularization (25 min)

* **The Capacity vs. Generalization Trade-off:**
    * Discuss how deeper networks (more parameters) can easily "memorize" training data.
    * *Visual Symptom:* Training loss continues to decrease, while validation loss begins to increase (the "U-shape" curve).
* **Regularization Techniques (The Cure):**
    * **L2 Regularization (Weight Decay):** Penalizing large weights in the loss function. In PyTorch, this is handled directly in the optimizer: `optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)`.
    * **Dropout:** Randomly "killing" neurons during training (setting their output to 0) to force the network to learn redundant representations.
        * *Key concept:* Dropout is only active during `.train()` mode and automatically disabled during `.eval()` mode.

## 2. Deep Dive: Optimization Algorithms (20 min)

* **Limitations of vanilla SGD:** Getting stuck in local minima or saddle points; slow convergence on diverse feature scales.
* **Momentum:** Accumulating previous gradients to "roll" over small bumps in the loss landscape.
* **Adaptive Learning Rates (Adam - Adaptive Moment Estimation):**
    * Why it's the default choice: It maintains individual learning rates for each parameter.
    * *Mechanism:* Tracks both the average of gradients (like momentum) and the average of squared gradients (to scale learning rates based on variance).

## 3. Lab: Building a Professional Training Pipeline (60 min)

**Objective:** Move beyond simple scripts and build a reusable, robust training function for CIFAR-10 (or FashionMNIST) that prevents overfitting.

**Core Tasks:**

1.  **Data Setup with Validation Split:**
    * Ensure students don't just have Train/Test. They *must* create a validation set from the training data for hyperparameter tuning during training.
    * *Tool:* `torch.utils.data.random_split`.

2.  **Implementing Regularization:**
    * Define a deeper CNN (prone to overfitting) and insert `nn.Dropout(p=0.5)` layers between fully connected layers.
    * Use `optim.Adam` with a small `weight_decay` (e.g., 1e-4).

3.  **The "Pro" Training Loop:**
    * Create a function `train_model(model, train_loader, val_loader, optimizer, epochs, patience)`:
        * **Metric Tracking:** Initialize lists to store train_loss, val_loss, train_acc, val_acc for every epoch.
        * **Validation Phase:** After every training epoch, switch to `model.eval()` and `torch.no_grad()` to compute metrics on the validation set.
        * **Model Checkpointing:** If the current epoch's validation accuracy is better than the best seen so far, save the model state: `torch.save(model.state_dict(), 'best_model.pth')`.
        * **Early Stopping:** If validation loss hasn't improved for `patience` epochs, stop training immediately to save compute resources.

4.  **Visualization:**
    * Plot the training vs. validation loss curves. Successfully completed labs should show these two curves staying relatively close together due to regularization.

## 4. Wrap-Up and Reflection (15 min)

**Reflection Questions:**

1.  Why is it critical to use `model.eval()` during validation? What specifically changes in the network's behavior? (Hint: Dropout and Batch Normalization).
2.  If your training loss is high and your validation loss is also high, do you need more regularization or a more complex model?
3.  Why does **Early Stopping** act as a form of regularization itself?

---

## 5. Resources

* [Sebastian Ruder's Overview of Gradient Descent Algorithms](https://ruder.io/optimizing-gradient-descent/) (Standard reference for optimizer deep dives).
* [PyTorch documentation on `optim`](https://pytorch.org/docs/stable/optim.html).
* [Visualizing the Loss Landscape of Neural Nets](https://losslandscape.com/).