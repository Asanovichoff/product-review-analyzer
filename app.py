import streamlit as st
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

# Page configuration
st.set_page_config(
    page_title="Product Review Analyzer",
    page_icon="⭐",
    layout="wide"
)

# Load the saved model and tools
@st.cache_resource
def load_models():
    """Load the trained model, vectorizer, and preprocessing tools"""
    try:
        with open('sentiment_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        with open('preprocessing_tools.pkl', 'rb') as f:
            tools = pickle.load(f)
        return model, vectorizer, tools
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run 'train_model.py' first.")
        st.stop()

def preprocess_text(text, ps, stopwords_set):
    """Clean and preprocess review text"""
    review = re.sub('[^a-zA-Z]', ' ', str(text))
    review = review.lower()
    review = review.split()
    review = [ps.stem(word) for word in review if word not in stopwords_set]
    return ' '.join(review)

def predict_sentiment(text, model, vectorizer, tools):
    """Predict sentiment of a review"""
    cleaned_text = preprocess_text(text, tools['stemmer'], tools['stopwords'])
    vectorized = vectorizer.transform([cleaned_text]).toarray()
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]
    return prediction, probability, cleaned_text

# Load models
model, vectorizer, tools = load_models()

# Title and description
st.title("⭐ Product Review Analyzer")
st.markdown("""
This app analyzes product reviews and predicts whether they are **Positive** or **Negative** using Natural Language Processing.
**Enhanced with 98.9% accuracy** - trained on 5,009 diverse product reviews across multiple categories!
Enter a review below or upload multiple reviews to analyze!
""")

# Sidebar
st.sidebar.image("download.png")
st.sidebar.title("📊 Sentiment Analyzer")

st.sidebar.markdown("---")

# Model Performance
st.sidebar.header("🎯 Model Performance")
col1, col2 = st.sidebar.columns(2)
col1.metric("Accuracy", "98.9%", delta="Excellent")
col2.metric("Model", "NB")

st.sidebar.progress(0.989)
st.sidebar.caption("Trained on 5,009 reviews")

st.sidebar.markdown("---")

# How it works
st.sidebar.header("⚙️ How It Works")
st.sidebar.markdown("""
1. 🧹 **Clean** text & remove special chars
2. ✂️ **Stem** words to root form
3. 🔢 **Convert** to numbers (1500 features)
4. 🤖 **Predict** using ML model
""")

st.sidebar.markdown("---")

# Quick Tips
st.sidebar.header("💡 Pro Tips")
st.sidebar.info("""
✅ **For best results:**
- Use clear, descriptive language
- Include specific details
- Mention product features
- Express your true opinion
""")

st.sidebar.markdown("---")

# Stats
st.sidebar.caption("📈 Features: 1500 words")
st.sidebar.caption("🎓 Algorithm: Multinomial Naive Bayes")
st.sidebar.caption("📦 Training Data: Product Reviews (5,009 samples)")

# Main tabs
tab1, tab2 = st.tabs(["📝 Single Review", "📊 Batch Analysis"])

# TAB 1: Single Review Analysis
with tab1:
    st.header("Analyze a Single Review")
    
    review_input = st.text_area(
        "Enter your review:",
        height=150,
        placeholder="Type or paste a product review here..."
    )
    
    if st.button("🔍 Analyze Review", type="primary"):
        if review_input:
            with st.spinner("Analyzing..."):
                prediction, probability, cleaned = predict_sentiment(
                    review_input, model, vectorizer, tools
                )
                
                # Display results
                st.markdown("---")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("📊 Results")
                    if prediction == 1:
                        st.success("😊 **POSITIVE** Review")
                        confidence = probability[1] * 100
                    else:
                        st.error("😞 **NEGATIVE** Review")
                        confidence = probability[0] * 100
                    
                    st.metric("Confidence", f"{confidence:.1f}%")
                    
                    # Probability bar chart
                    fig, ax = plt.subplots(figsize=(6, 2))
                    categories = ['Negative', 'Positive']
                    colors = ['#ff4444', '#44ff44']
                    ax.barh(categories, probability, color=colors, alpha=0.7)
                    ax.set_xlim(0, 1)
                    ax.set_xlabel('Probability')
                    for i, v in enumerate(probability):
                        ax.text(v + 0.02, i, f'{v:.2%}', va='center')
                    st.pyplot(fig)
                
                with col2:
                    st.subheader("🔧 Preprocessing")
                    st.write("**Original Text:**")
                    st.write(f"{review_input}")
                    st.write("**Cleaned Text:**")
                    st.code(cleaned)
                    st.write("**Word Count:**")
                    st.write(f"Original: {len(review_input.split())} words")
                    st.write(f"After cleaning: {len(cleaned.split())} words")
        else:
            st.warning("Please enter a review to analyze!")

# TAB 2: Batch Analysis
with tab2:
    st.header("Analyze Multiple Reviews")
    st.write("Upload a CSV file with reviews to analyze in bulk")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="CSV should have a column named 'Review' or 'review'"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # Find review column (case insensitive)
            review_col = None
            for col in df.columns:
                if col.lower() in ['review', 'text', 'comment']:
                    review_col = col
                    break
            
            if review_col is None:
                st.error("Could not find 'Review' column in the CSV file!")
            else:
                st.success(f"✓ Loaded {len(df)} reviews")
                
                if st.button("🚀 Analyze All Reviews", type="primary"):
                    with st.spinner("Analyzing all reviews..."):
                        predictions = []
                        confidences = []
                        
                        progress_bar = st.progress(0)
                        for idx, review in enumerate(df[review_col]):
                            pred, prob, _ = predict_sentiment(
                                review, model, vectorizer, tools
                            )
                            predictions.append(pred)
                            confidences.append(prob[pred] * 100)
                            progress_bar.progress((idx + 1) / len(df))
                        
                        df['Sentiment'] = ['Positive' if p == 1 else 'Negative' for p in predictions]
                        df['Confidence'] = confidences
                        
                        st.success("✓ Analysis complete!")
                        
                        # Summary statistics
                        col1, col2, col3 = st.columns(3)
                        positive_count = sum(predictions)
                        negative_count = len(predictions) - positive_count
                        
                        col1.metric("Total Reviews", len(predictions))
                        col2.metric("Positive Reviews", f"{positive_count} ({positive_count/len(predictions)*100:.1f}%)")
                        col3.metric("Negative Reviews", f"{negative_count} ({negative_count/len(predictions)*100:.1f}%)")
                        
                        # Visualizations
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Pie chart
                            fig, ax = plt.subplots(figsize=(6, 6))
                            colors = ['#ff6b6b', '#51cf66']
                            ax.pie([negative_count, positive_count], 
                                   labels=['Negative', 'Positive'],
                                   autopct='%1.1f%%',
                                   colors=colors,
                                   startangle=90)
                            ax.set_title('Sentiment Distribution')
                            st.pyplot(fig)
                        
                        with col2:
                            # Confidence distribution
                            fig, ax = plt.subplots(figsize=(6, 6))
                            ax.hist(confidences, bins=20, color='skyblue', edgecolor='black')
                            ax.set_xlabel('Confidence (%)')
                            ax.set_ylabel('Frequency')
                            ax.set_title('Confidence Distribution')
                            st.pyplot(fig)
                        
                        # Show results table
                        st.subheader("📋 Detailed Results")
                        st.dataframe(
                            df[[review_col, 'Sentiment', 'Confidence']],
                            use_container_width=True
                        )
                        
                        # Download results
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv,
                            file_name="sentiment_analysis_results.csv",
                            mime="text/csv"
                        )
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
    else:
        st.info("💡 Upload a CSV file to get started!")
        
        # Show example format
        with st.expander("📄 See example CSV format"):
            example_df = pd.DataFrame({
                'Review': [
                    'Great product, highly recommended!',
                    'Terrible quality, do not buy.',
                    'Average product, nothing special.'
                ]
            })
            st.dataframe(example_df)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Built with Streamlit, scikit-learn, and NLTK | Natural Language Processing Project</p>
</div>
""", unsafe_allow_html=True)

