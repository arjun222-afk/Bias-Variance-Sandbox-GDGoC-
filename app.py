# Importing the necessary libraries

import numpy as np  # for mathematical operations and working with arrays
import streamlit as st # for building web application
import matplotlib.pyplot as plt # for graphs, charts and visuals
from sklearn.preprocessing import PolynomialFeatures # for creating the polynomial features
from sklearn.model_selection import train_test_split # for splitting the data into training and validation
from sklearn.linear_model import LinearRegression # ML model
from sklearn.metrics import mean_squared_error # metric to calculate the error (mse - average of sqaured differ. between predicted and true value)

# App title
st.set_page_config(page_title="Bias-Variance Sandbox (GDGOC LDCE")
st.header("Bias-Variance Sandbox (Google Developers Group On Campus LDCE)")
st.write("Use the sliders to understand how data noise and polynomial degree affect bias, variance and generalization")

# Sidebar
st.sidebar.header("Parameters")
st.sidebar.markdown("Change these values to understand how the model behaves")
random_state = st.sidebar.number_input("Random Seed",min_value=0, max_value=999,value=42,step=1) # same seed means same randomized data
n_samples = st.sidebar.slider("No. of Data Point", min_value=30,max_value=500,value=150,step=10) # more value means more data to learn
noise = st.sidebar.slider("Noise Level (ε):", min_value=0.0, max_value=1.5,value=0.2, step=0.01) # higher noise will lead to more random variation
degree = st.sidebar.slider("Polynomial Degree:", min_value=0, max_value=20, value=3, step=1) # higher degree will increase the complexity of model
fraction = st.sidebar.slider("Validation Fraction",min_value=0.1,max_value=0.5,value=0.3,step=0.05) # fraction of data which will be used for validation (30%)

adjust_parameters = st.sidebar.button("Adjust")
# Synthetic Data Generation
if adjust_parameters:
    np.random.seed(random_state) # seed() - produces random value which are consistent in every iteration
    X = np.random.uniform(-5,5,size=(n_samples,1))  # random values lies from -5 to 5 (2D Array)
    y_true = np.sin(X).ravel() # ravel() is a function which will convert the values in 1D Array
    y = y_true + np.random.normal(0,noise,size=y_true.shape)  # adds noise (imperfect noisy observations of sin(x))

    # y = perfect values of sin(x) (centre target of the disk)
    # np.random.normal(..) - small random errors (little shaking hands)
    # y = noisy observations (real world data, the point on which the dart lands)

    # Train Test Split
    X_train, X_val, Y_train, Y_val = train_test_split(X,y,test_size=fraction, random_state=random_state) # reproducibile randomness and splitting (cards example)

    # Polynomial Regression
    poly = PolynomialFeatures(degree=degree, include_bias=True) # curvy line (quadratic, cubin ^4, ^5, etc.)
    X_train_poly = poly.fit_transform(X_train) # learns transformation on training set (70%)
    X_val_poly = poly.transform(X_val) # applies same transformation on testing set (30%)

    # Linear Regression and predictions
    model = LinearRegression() # main model - regression objects
    model.fit(X_train_poly, Y_train) # training the model on training set
    y_train_preds = model.predict(X_train_poly)  # predicts output (training set)
    y_val_preds = model.predict(X_val_poly) # predicts output (validation set)

    # Metrics (MSE - helps in determinging overfitting (low MSE -> better fit)
    mse_train = mean_squared_error(Y_train, y_train_preds) # high training MSE -> model not learning
    mse_val = mean_squared_error(Y_val, y_val_preds) # Big gap between training and validation MSE → overfitting.

    # Curve
    x_plot = np.linspace(-5,5,500).reshape(-1,1)
    y_plot_true = np.sin(x_plot)
    y_plot_pred = model.predict(poly.transform(x_plot))

    # Insights to be displayed
    if mse_val > mse_train * 1.5:
        insight = "Overfitting: Traning Error is lower than validation error.\nModel Performs great on training but poorly on validation. Try reducing the polynomial order"
    elif (mse_train + mse_val) / 2 > noise ** 2 * 4:
        insight = "Underfitting: Both training and validation errors are high.\nModel is too simple to capture patterns. Try increasing polynomial order."
    else:
        insight = "Good Generalization: Training and Validation Errors are close.\nModel generalizes perfectly with new data. Model has learned the pattern without noise"

    # Overfitting: Validation error ≫ Training error.
    # Underfitting: Both errors are large → model too simple.
    # Good Generalization: Both errors close → model learned pattern without noise.

    # Scatter Plot
    fig,axis = plt.subplots(figsize=(12,7))
    axis.scatter(X_train, Y_train, color="blue",alpha=0.6, label="Training Data",s=50) # alpha is for transperenct
    axis.scatter(X_val,Y_val,color="red",alpha=0.6,label="Validation Data",s=50) # s is for size
    axis.plot(x_plot,y_plot_true,"g--",linewidth=2,label="True fucntion (sin x)")
    axis.plot(x_plot,y_plot_pred,"black",linewidth=2,label=f"Model fit (deg={degree})")
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.legend(loc="upper right")
    axis.set_title("Bias-Variance Sandbox")
    st.pyplot(fig)

    # Metrics and Insights
    st.subheader("Errors")
    col1, col2 = st.columns(2)
    col1.metric("Training MSE:",f"{mse_train:.4f}")
    col2.metric("Validation MSE:",f"{mse_val:.4f}")

    st.subheader("Insights:")
    st.info(insight)


    # Conclusion (Notes/Points for Juniors)
    st.subheader("Quick Learning Guide / Notes:")
    st.write (
        """
        **Underfitting** happens when:\n
            - Model is too simple (lower polynomial order)\n
            - Can't capture the sine wave pattern (uniform curve-type)\n
            - Ex: Using a straight line (degree = 1) to fit a curve
        
        **Overfitting** happens when:\n
            - Model is too complex (very high polynomial order)\n
            - Memorizes trainging data including noise\n
            - Ex: Using degree = 15 with limited data points
            
        **Good Generalization** happens when:\n
            - Model Complexity is Right and Perfect\n
            - Model learned the patterns exactly, not the noise\n
            - Ex: Using the degree = 3 or 4 for sine wave
        
        **Tips for Experimentation**\n
        1. Start with low complexity (order=1) and increase gradually\n
        2. Carefully observe change in validation error with respect to training error\n
        3. Try different noise levels to see their impact on both errors\n
        4. More data points generally help prevent overfitting    
        """)
else:
    st.info("Adjust the sliders to click **Adjust** to see results")
# footer
st.markdown("-----")
st.caption("Made with ❤️| Developed for Google Developers Group On-Campus LDCE [GDGoC - LDCE]")
st.caption("Developed by Arjun Jani [IT]")
st.caption("L.D. College of Engineering, Navrangpura, Ahemedabad")