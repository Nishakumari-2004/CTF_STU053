# STU053 – CTF Challenge Solver

This repository contains the solution code and supporting data files for the **STU053 CTF Challenge**.  

## Repository Structure
```
STU053/
│
├── venv/
├── .gitignore
├── books.csv
├── reviews.csv
├── flag1.txt
├── flag2.txt
├── flag3.txt
└── solver.py
```

## Overview

### FLAG1 – Find Hidden Hash in Review Text
- Computes SHA-256 hash of user ID.
- Finds matching review.
- Generates FLAG1.

### FLAG2 – Fake Review Hash
```
FLAG2{HASHFRAGMENT}
```

### FLAG3 – SHAP Review Analysis
- Train TF-IDF + Logistic Regression.
- Run SHAP.
- Top 3 genuine words + user ID → hash → FLAG3.

## How to Run
```
pip install pandas numpy nltk shap scikit-learn
python solver.py
```
