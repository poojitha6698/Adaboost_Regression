import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from src.data_loader import load_data
from src.feature_engineering import feature_engineering
from src.data_preprocessing import preprocess_data
from src.eda import generate_eda
from src.model_training import train_model
from src.model_evaluation import evaluate_model


# Page Configuration
st.set_page_config(
    page_title='AdaBoost Regression ML Project',
    layout='wide'
)

st.title('AdaBoost Regression ML Project')


# Load Dataset
df = load_data('ENB2012_data.csv')


# Sidebar Navigation
st.sidebar.header('Navigation')

option = st.sidebar.radio(
    'Select Section',
    [
        'Dataset Preview',
        'EDA',
        'Feature Engineering',
        'Model Training',
        'Prediction'
    ]
)


# Dataset Preview Section
if option == 'Dataset Preview':

    st.subheader('Dataset Preview')

    st.write(df.head())

    st.subheader('Dataset Shape')
    st.write(df.shape)

    st.subheader('Dataset Columns')
    st.write(df.columns.tolist())

    st.subheader('Statistical Summary')
    st.write(df.describe())


# EDA Section
elif option == 'EDA':

    st.subheader('Exploratory Data Analysis')

    generate_eda(df)

    st.image(
        'images/correlation_heatmap.png',
        caption='Correlation Heatmap'
    )

    st.image(
        'images/pairplot.png',
        caption='Pairplot'
    )

    st.image(
        'images/distribution_plot.png',
        caption='Distribution Plot'
    )


# Feature Engineering Section
elif option == 'Feature Engineering':

    st.subheader('Feature Engineering')

    engineered_df = feature_engineering(df)

    st.write(engineered_df.head())

    st.subheader('Engineered Dataset Shape')
    st.write(engineered_df.shape)


# Model Training Section
elif option == 'Model Training':

    st.subheader('AdaBoost Regression Model Training')

    target_column = st.selectbox(
        'Select Target Column',
        df.columns
    )

    engineered_df = feature_engineering(df)

    X_train, X_test, y_train, y_test, feature_columns = preprocess_data(
        engineered_df,
        target_column
    )

    if st.button('Train Model'):

        with st.spinner('Training AdaBoost Regression Model...'):

            model, best_params = train_model(
                X_train,
                y_train
            )

            predictions = model.predict(X_test)

            metrics = evaluate_model(
                y_test,
                predictions
            )

            st.success('Model Trained Successfully!')

            # Best Parameters
            st.subheader('Best Hyperparameters')
            st.write(best_params)

            # Metrics
            st.subheader('Evaluation Metrics')
            st.write(metrics)

            # Feature Importance
            feature_importance = pd.DataFrame({
                'Feature': feature_columns,
                'Importance': model.feature_importances_
            })

            fig = px.bar(
                feature_importance,
                x='Feature',
                y='Importance',
                title='Feature Importance'
            )

            st.plotly_chart(fig)


# Prediction Section
elif option == 'Prediction':

    st.subheader('Prediction Section')

    try:

        model = joblib.load(
            'saved_models/adaboost_model.pkl'
        )

        scaler = joblib.load(
            'saved_models/scaler.pkl'
        )

        feature_columns = joblib.load(
            'saved_models/feature_columns.pkl'
        )

        input_data = []

        st.subheader('Enter Feature Values')

        for feature in feature_columns:

            value = st.number_input(
                f'Enter {feature}',
                value=0.0
            )

            input_data.append(value)

        if st.button('Predict'):

            input_array = np.array(
                input_data
            ).reshape(1, -1)

            input_scaled = scaler.transform(
                input_array
            )

            prediction = model.predict(
                input_scaled
            )

            st.success(
                f'Predicted Value: {prediction[0]}'
            )

    except FileNotFoundError:

        st.error(
            'Model files not found. Please train the model first.'
        )