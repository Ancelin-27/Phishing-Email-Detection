# Phishing Email Detection 

A machine learning project that detects phishing emails by analyzing email content and classifying them as either Phishing or Safe using Scikit-learn.

## Features
* Train on phishing and legitimate email datasets
* Extract textual features from emails
* Classify emails as Phishing or Safe
* Display accuracy score
* Generate confusion matrix
* Predict custom email messages

## Technologies Used
* Python
* Pandas
* NumPy
* Scikit-learn
* OpenPyXL

## Dataset
* Contains email text and corresponding labels
* Label 1 = Phishing Email
* Label 0 = Safe Email

## Algorithm Used
* TF-IDF Vectorization
* Multinomial Naive Bayes Classifier

## Project Workflow
* Load dataset
* Preprocess email data
* Convert text into numerical features
* Split data into training and testing sets
* Train the machine learning model
* Evaluate model performance
* Predict new email messages

## Installation

```bash
pip install -r requirements.txt
