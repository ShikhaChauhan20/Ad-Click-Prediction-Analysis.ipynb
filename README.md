# AdPredictor — Self-Learned Ad-Click Prediction

Predicts whether a user will click on an ad using a **Semi-Supervised Self-Learning** model (97% accuracy) backed by an **Epsilon-Greedy Reinforcement Learning** agent that self-corrects targeting failures.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python predict.py --train

# Predict from the command line
python predict.py --predict \
    --time-on-site 60 --age 30 --income 55000 \
    --internet-usage 200 --male 1

# Or use interactive mode
python predict.py --interactive
```

## Project Structure

| File | Description |
|------|-------------|
| `predict.py` | CLI tool — train, predict, or run interactively |
| `Self_Learned_Model.ipynb` | Jupyter notebook with full analysis and visualizations |
| `advertising.csv` | Dataset (1 000 records) |
| `requirements.txt` | Python dependencies |

## How It Works

1. **Self-Learning** — `SelfTrainingClassifier` wraps Logistic Regression and pseudo-labels unlabeled data at >80% confidence.
2. **RL Correction** — An Epsilon-Greedy agent treats ad delivery as a Multi-Armed Bandit, shifting budget away from low-CTR ads automatically.
3. **Feature Insight** — `Daily Internet Usage` is the strongest click predictor according to model coefficients.

## Tech Stack

Python 3.10 | Scikit-Learn | Pandas | NumPy | Matplotlib | Seaborn

## Team

| Name | Role |
|------|------|
| Shikha Chauhan | Lead Developer & Data Science |
| Mantasha Fatima | ML Research & Documentation |
| Archie Chauhan | Data Analysis & Visualization |
| Riddhi Dayani | Model Evaluation & Testing |

**B.Tech CSE — Batch 2024-2028, Semester 4**

