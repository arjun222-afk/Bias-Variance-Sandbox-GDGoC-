# Bias-Variance Sandbox
An interactive web application built with Streamlit to visualize and understand the bias-variance tradeoff in machine learning through polynomial regression.

## Overview

This educational tool helps students and ML practitioners understand fundamental concepts of model complexity, underfitting, and overfitting by providing real-time visualization of how different parameters affect model performance.

## Features

- Interactive Parameter Control: Adjust noise levels, polynomial degrees, and dataset size in real-time
- Visual Feedback: See how your model fits the data with training and validation split visualization
- Performance Metrics: Real-time calculation of Training and Validation MSE
- Intelligent Insights: Automatic detection of underfitting, overfitting, or good generalization
- Educational Notes: Built-in learning guide for quick reference

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
git clone <your-repository-url>
cd bias-variance-sandbox

3. Install required packages:
pip install -r requirements.txt

### Requirements

Create a requirements.txt file with the following dependencies:
- numpy
- streamlit
- matplotlib
- scikit-learn

## Usage

1. Run the Streamlit app:
- streamlit run app.py

2. Open your browser and navigate to http://localhost:8501

3. Use the sidebar to adjust parameters:
   - Random Seed: Control reproducibility (0-999)
   - No. of Data Points: Amount of training data (30-500)
   - Noise Level: Amount of random variation (0.0-1.5)
   - Polynomial Degree: Model complexity (1-20)
   - Validation Fraction: Proportion of data for validation (0.1-0.5)

4. Click "Adjust" to regenerate and visualize the model

## Understanding the Visualization

### Color Coding
- Blue dots: Training data points
- Red dots: Validation data points
- Green dashed line: True underlying function (sin x)
- Black line: Your fitted polynomial model

### Performance Metrics
- Training MSE: Error on training data
- Validation MSE: Error on validation data

### Model States

#### Underfitting
- When: Validation MSE > Training MSE significantly
- Cause: Model too simple (low polynomial degree)
- Solution: Increase polynomial degree

#### Overfitting
- When: Both training and validation errors are high
- Cause: Model too complex (high polynomial degree)
- Solution: Reduce polynomial degree or add more data

#### Good Generalization
- When: Training and validation errors are close and low
- Cause: Optimal model complexity
- Result: Model learns patterns without memorizing noise

## Learning Objectives

By using this tool, you will understand:

1. Bias-Variance Tradeoff: Balance between model simplicity and complexity
2. Underfitting: When models are too simple to capture patterns
3. Overfitting: When models memorize training data including noise
4. Generalization: How models perform on unseen data
5. Impact of Noise: How data quality affects model performance
6. Training vs Validation: Why we split data and what it tells us

## Experimentation Tips

1. Start Simple: Begin with degree=1 and gradually increase
2. Observe Patterns: Watch how validation error changes relative to training error
3. Try Extremes: Test degree=1 (underfitting) and degree=15+ (overfitting)
4. Vary Noise: See how noise level affects the optimal polynomial degree
5. Data Size: Experiment with more data points to reduce overfitting

## Project Structure
GDGOC/
 - ├── app.py          
 - ├── requirements.txt
 - ├── README.md             
 - └── .gitignore            

## Technical Details

### Algorithm
- Model: Polynomial Regression using Linear Regression with Polynomial Features
- True Function: sin(x) over range [-5, 5]
- Metric: Mean Squared Error (MSE)

### Libraries Used
- NumPy: Numerical computations and array operations
- Streamlit: Web application framework
- Matplotlib: Data visualization
- Scikit-learn: Machine learning algorithms and utilities

## Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Improve documentation
- Submit pull requests

## Authors

Arjun Jani
Developed for Google Developers Group On-Campus LDCE [GDGoC LDCE]

## Institution

L.D. College of Engineering
Navrangpura, Ahmedabad

## License

This project is created for educational purposes as part of GDGoC LDCE activities.

## Acknowledgments

- Google Developers Group On-Campus LDCE
- L.D. College of Engineering
- All contributors and users of this educational tool

## Contact

For questions, suggestions, or collaboration:
- Institution: L.D. College of Engineering
- Community: GDGoC LDCE

---

Made with love for the ML community by GDGoC - LDCE

Happy Learning!