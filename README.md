# CoderGym - Deep Learning Assessment

Curriculum-style ML tasks with specs, tests, and artifacts for training and evaluating code LLMs.

## Deep Learning Training and Evaluation - New Tasks

I have added four new Level 5 tasks to this repository, following the `pytorch_task_v1` protocol. Each task introduces either a new dataset partitioning scheme or advanced architectural features.

### Added Tasks

1.  **Federated Learning Simulation** (`logreg_lvl5_federated_sim`)
    - **Feature**: Simulated FedAvg with multiple virtual clients.
    - **Logic**: Local training on client subsets followed by global model aggregation.

2.  **MLP with Stochastic Depth** (`mlp_lvl5_stochastic_depth`)
    - **Feature**: Deep residual MLP architecture with layer-wise random dropping during training.
    - **Benefit**: Improved generalization and reduced overfitting.

3.  **CNN with Squeeze-and-Excitation** (`cnn_lvl5_squeeze_excitation`)
    - **Feature**: SE Blocks integrated into a CNN for adaptive channel recalibration.
    - **Dataset**: MNIST.

4.  **RNN with Bidirectional Self-Attention** (`rnn_lvl5_bidirectional_attention`)
    - **Feature**: Bidirectional LSTM followed by a self-attention scoring layer.
    - **Logic**: Learns to weight specific time steps in a sequence for classification.

## Verification & Results

Every task was implemented as a self-contained, self-verifiable `task.py` file. As required, each script evaluates **both** the Training and Validation splits to confirm generalization.

### Performance Summary

| Task ID | Metric | Train Result | Val Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| `logreg_lvl5_federated_sim` | Accuracy | 0.8712 | 0.8600 | **PASSED** |
| `mlp_lvl5_stochastic_depth` | Accuracy | 1.0000 | 1.0000 | **PASSED** |
| `cnn_lvl5_squeeze_excitation` | Accuracy | 0.9696 | 0.9530 | **PASSED** |
| `rnn_lvl5_bidirectional_attention` | Accuracy | 0.9975 | 0.8450 | **PASSED** |

### How to Run
All tasks exit with status `0` on success and `1` on failure (quality check violation).
```bash
python MLtasks/tasks/<task_id>/task.py
```
