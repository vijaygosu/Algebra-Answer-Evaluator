# Algebraic Answer Evaluation using Machine Learning Models

## 📘 Overview

This project explores the use of machine learning models to automatically evaluate algebraic answers submitted by students. The models were trained and tested on datasets comprising student answers and corresponding scores, covering algebraic topics like quadratic equations, inequalities, polynomials, and functions.

Two types of datasets were used:
- **`data_with_A`**: Contains only student answers.
- **`data_with_Q&A`**: Contains both the question and corresponding student answers.

The goal is to assess how well machine learning models can classify and predict scores based on answer-only data versus question-answer pairs.

---

## 🧠 Models Used

Each model was evaluated using both datasets and in two modes: **classification** and **regression**.

| Model File     | Algorithm             | Type(s) of Task         |
|----------------|------------------------|--------------------------|
| `dt_final`     | Decision Tree          | Classification & Regression |
| `knn_final`    | K-Nearest Neighbors    | Classification & Regression |
| `LR_CS`        | Logistic Regression    | Classification           |
| `LR_R`         | Linear Regression      | Regression               |
| `NB_CS`        | Naive Bayes            | Classification & Regression |
| `RF_final`     | Random Forest          | Classification & Regression |
| `svm_final`    | Support Vector Machine | Classification & Regression |
| `XGBoost`      | XGBoost                | Classification & Regression |

---

## 📊 Dataset Description

- Sourced from **real student answer papers**.
- Topics include: **Quadratic Equations**, **Inequalities**, **Polynomials**, **Functions**.
- Scores range from **0 to 5**.
- Data preprocessed using **MathBERT** and **T5 embeddings** to convert raw text to numerical form.

---

## 📈 Evaluation Metrics

### 🧪 Classification Models
- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**

### 📉 Regression Models
- **Root Mean Square Error (RMSE)**
- **R-squared (R²)**

---

## 📂 Project Structure

