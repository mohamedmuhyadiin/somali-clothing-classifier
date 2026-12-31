# Somali Clothing Image Classifier

Machine Learning course project, Master of Data Science, SIMAD University, 2026.

Student: Mohamed Muhyadin Sufi (Eng Carab). Lecturer: Dr. Fu'aad Misre Hassan.

The Streamlit app takes one product photo and predicts its class: Funaanad (T-shirt), Jaakad (jacket), Jeenis (jeans), Shaati (shirt), Surwaal (trousers) or Suut (suit).

## Results on the test set (693 images)

| Model | Macro-F1 |
|---|---|
| SVM on HOG, LBP, GLCM, HSV and shape features (used in the app) | 0.857 |
| Random Forest | 0.750 |
| CNN from scratch | 0.648 |
| KNN on 32 x 32 pixels | 0.543 |

SVM accuracy is 87.9%. The cleaned data has 4,476 images, and 3,000 of them are recoloured copies, so real shop photos may give different results.

## Files

- `app.py`: the Streamlit app
- `features.py`: feature extraction
- `ml1_svm.joblib`: the trained SVM
- `projects.json`: model path and class names
- `requirements.txt`: package versions

## Run on your computer

    pip install -r requirements.txt
    streamlit run app.py
