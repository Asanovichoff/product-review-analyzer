# Product Review Analyzer

A web application that analyzes product reviews and predicts sentiment using Natural Language Processing.

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Train the model:
```bash
python3 train_model.py
```

3. Run the application:
```bash
streamlit run app.py
```

4. Open browser at `http://localhost:8501`

## Usage

**Single Review**: Enter a review and get instant sentiment prediction.

**Batch Analysis**: Upload a CSV file with a "Review" column to analyze multiple reviews.

## Files

- `app.py` - Web application
- `train_model.py` - Model training script
- `review.tsv` - Training dataset
- `requirements.txt` - Dependencies

## Model

- Algorithm: Multinomial Naive Bayes
- Accuracy: 97.59%
- Features: Bag of Words with text preprocessing
