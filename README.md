## 📊 Phishing URL Dataset

### Dataset Information

This project uses a phishing URL dataset (`PhiUSIIL_Phishing_URL_Dataset-compressed.xlsx`) for training and evaluating the PhishGuard-AI phishing URL detection model.

**Important note:** The dataset is large, so GitHub may not display its contents directly in the browser.

### How to View or Download the Dataset

1. Open the `PhiUSIIL_Phishing_URL_Dataset-compressed.xlsx` file in the repository.
2. GitHub may display a message saying that the file is too large to preview.
3. Click **View raw** to download the dataset.
4. Open the downloaded `.xlsx` file using Microsoft Excel, Google Sheets, or Python (Pandas).

### View Dataset Using Python

```python
import pandas as pd

df = pd.read_excel("PhiUSIIL_Phishing_URL_Dataset-compressed.xlsx")

print(df.head())
print(df.shape)
df.info()
```

### Dataset Purpose

The dataset is used for:
- Training the phishing URL detection model.
- Analysing URL features.
- Identifying phishing and legitimate URLs.
- Evaluating the machine learning model.

**Note:** The dataset is provided for educational and research purposes as permitted by its original licence.
