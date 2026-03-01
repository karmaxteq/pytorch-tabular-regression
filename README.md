# PyTorch Tabular Regression

A compact PyTorch pipeline for training a fully-connected regression model on tabular data. The project includes data exploration utilities, end-to-end model training with learning-rate scheduling and early stopping, and evaluation helpers for generating predictions once trained weights are available.

## Key Features
- Cleans and scales numeric features with `scikit-learn` before feeding them into the network.
- Modular `Dataset` / `DataLoader` wrappers for both supervised training and evaluation-only workloads.
- Deep fully-connected architecture with batch normalisation, dropout regularisation, and learning-rate scheduling based on validation MAE.
- Automatic checkpointing of the best-performing model during training.

## Repository Layout
- `deep_learning_model.py` — main training / evaluation entry point.
- `data_exploration.py` — quick exploratory analysis helpers.
- `requirements.txt` — runtime dependencies.

Generated artefacts such as model checkpoints or Excel outputs are ignored by default (see `.gitignore`).

## Getting Started
1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Prepare your dataset with the following schema:
   - Target column: `Y`
   - Feature columns: `X1`, `X2`, `X3`, etc. (numeric)
   - Save as Excel file (`.xlsx`) or modify the code to use CSV format
3. Place your dataset files in the project root (e.g., `training_data.xlsx`, `eval_data.xlsx`).

## Training
Run the main script to train the model and generate validation metrics:
```bash
python deep_learning_model.py
```
The script automatically splits the provided training data into training/validation folds, scales the features, and stores the best checkpoint at `best_model.pth` (ignored by Git). Training and validation loss curves are also saved to disk for inspection.

## Generating Predictions
After training, the script updates the evaluation Excel file in-place with predictions in the `Y` column. Adjust the output path inside `deep_learning_model.py` if you prefer a separate file.

## Using Your Own Data
This project is designed to work with any tabular regression dataset:
1. Prepare an Excel file with columns: `Y` (target), `X1`, `X2`, ... (features)
2. Update the filename in `deep_learning_model.py` line 180-181
3. Run the training script

## Roadmap Ideas
- Replace the basic feed-forward network with architectures tailored to sequential dependencies.
- Log experiments with TensorBoard or Weights & Biases for richer observability.
- Add command-line arguments to control training hyperparameters and file paths.
- Add support for CSV input format.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing
Contributions are welcome! Please feel free to submit issues or pull requests.
