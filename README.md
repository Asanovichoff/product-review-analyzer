# Product Review Analyzer

A powerful web application that analyzes product reviews and predicts sentiment using Natural Language Processing with **98.9% accuracy**.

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

## Features

- 🔍 **Single Review Analysis**: Analyze individual reviews with confidence scores
- 📊 **Batch Processing**: Upload CSV files for bulk sentiment analysis
- 📈 **Visual Analytics**: Interactive charts and performance metrics
- 🎯 **High Accuracy**: 98.9% accuracy with robust preprocessing
- 🚀 **Easy to Use**: Simple Streamlit interface

## Files

- `app.py` - Streamlit web application
- `train_model.py` - Model training and evaluation script
- `preProcessing.py` - Text preprocessing utilities
- `review.tsv` - Training dataset (5,009 reviews)
- `requirements.txt` - Python dependencies
- `sample_reviews.csv` - Example data for testing

## Model

- **Algorithm**: Multinomial Naive Bayes
- **Accuracy**: 98.9% (Enhanced with expanded dataset)
- **Training Data**: 5,009 diverse product reviews
- **Features**: Bag of Words with advanced text preprocessing
- **Categories**: Electronics, Clothing, Home & Garden, Books, Beauty

## Performance

- **Precision**: 99% for both positive and negative classifications
- **Recall**: 99% for both positive and negative classifications
- **F1-Score**: 99% for both positive and negative classifications
- **Training Samples**: 5,009 reviews (2x increase from original dataset)

## Screenshots

![Product Review Analyzer](download.png)

## Technologies Used

- **Frontend**: Streamlit
- **ML Framework**: scikit-learn
- **NLP**: NLTK
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is open source and available under the [MIT License](LICENSE).
