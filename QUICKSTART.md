# 🚀 Quick Start Guide

## Getting Started in 3 Steps

### 1️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Run the Web App
```bash
streamlit run app.py
```

### 3️⃣ Open in Browser
The app will automatically open at: **http://localhost:8501**

---

## 📁 Project Structure

```
Product-Review-Analyzer/
├── app.py                      # 🌐 Main web application (Run this!)
├── train_model.py              # 🤖 Model training script
├── preProcessing.py            # 📝 Original preprocessing code
├── requirements.txt            # 📦 Python dependencies
├── README.md                   # 📖 Full documentation
├── QUICKSTART.md              # ⚡ This file
│
├── review.tsv                  # 📊 Training dataset (2,486 reviews)
├── sample_reviews.csv          # 🧪 Sample test data
│
├── sentiment_model.pkl         # 🧠 Trained model (97.6% accuracy)
├── vectorizer.pkl              # 🔢 Bag of Words vectorizer
├── preprocessing_tools.pkl     # 🛠️ Preprocessing tools
└── download.png                # 🖼️ Sidebar image
```

---

## 🎯 Features

- ✅ **Single Review Analysis** - Analyze individual reviews instantly
- ✅ **Batch Processing** - Upload CSV and analyze hundreds of reviews
- ✅ **Beautiful Visualizations** - Charts, metrics, and confidence scores
- ✅ **97.6% Accuracy** - Highly accurate predictions

---

## 💡 Usage Examples

### Analyze Single Review
1. Go to "📝 Single Review" tab
2. Type or paste a review
3. Click "🔍 Analyze Review"
4. View sentiment prediction and confidence

### Batch Analysis
1. Go to "📊 Batch Analysis" tab
2. Upload `sample_reviews.csv` or your own CSV file
3. Click "🚀 Analyze All Reviews"
4. Download results

---

## 🔧 Retrain Model (Optional)

If you want to retrain with new data:
```bash
python3 train_model.py
```

This will regenerate:
- sentiment_model.pkl
- vectorizer.pkl
- preprocessing_tools.pkl

---

## 📊 Model Details

- **Algorithm**: Multinomial Naive Bayes
- **Accuracy**: 97.59%
- **Features**: 1,500 most frequent words
- **Training Data**: 2,486 restaurant reviews
- **Preprocessing**: Stemming + Stopword removal

---

## 🆘 Troubleshooting

**Issue**: Model files not found
**Solution**: Run `python3 train_model.py` first

**Issue**: Missing dependencies
**Solution**: Run `pip install -r requirements.txt`

**Issue**: Port 8501 already in use
**Solution**: Run `streamlit run app.py --server.port 8502`

---

## 🌟 Happy Analyzing!

Built with ❤️ using Python, Streamlit, scikit-learn, and NLTK

