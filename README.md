# Urban Parking Demand Forecasting

## Overview

This project implements an intelligent urban parking demand forecasting system using a hybrid deep learning model called **xLSTM-Informer**. The system combines Extended Long Short-Term Memory (xLSTM) networks with the Informer architecture to provide accurate predictions of parking demand based on historical data.

The application features a modern web interface built with Flask, allowing users to upload time-series data and receive real-time parking demand forecasts. The model leverages multiple deep learning techniques including convolutional layers, attention mechanisms, bidirectional LSTMs, and GRU networks for optimal performance.

## Features

- **Hybrid Deep Learning Model**: Integrates xLSTM and Informer architectures for superior forecasting accuracy
- **Web-Based Interface**: User-friendly Flask application with modern glassmorphism design
- **Real-time Predictions**: Upload CSV data and get instant parking demand forecasts
- **Data Visualization**: Built-in analysis and visualization capabilities in Jupyter notebooks
- **Scalable Architecture**: Modular design supporting easy extension and customization

## Technologies Used

### Backend
- **Python 3.x**
- **Flask** - Web framework
- **TensorFlow/Keras** - Deep learning framework
- **Scikit-learn** - Machine learning utilities
- **Pandas & NumPy** - Data processing
- **MySQL** - Database (via PyMySQL)

### Frontend
- **HTML5/CSS3** - Modern responsive design
- **JavaScript** - Client-side validation

### Data Science
- **Jupyter Notebook** - Analysis and model development
- **Matplotlib & Seaborn** - Data visualization
- **Scikit-learn** - Model evaluation metrics

## Project Structure

```
UrbanParkingDemand/
├── Main.py                 # Flask web application and model inference
├── Informer.py            # Custom attention layer implementation
├── ProposeParkingDemand.ipynb    # Model development and analysis notebook
├── ExtensionParkingDemand.ipynb  # Extended model experimentation
├── Dataset/
│   ├── Smart_Parking_Management.csv  # Training dataset
│   └── testData.csv                  # Test dataset
├── model/
│   ├── data.npy                      # Preprocessed training data
│   ├── extension_weights.keras       # Trained model weights
│   ├── lstm_weights.hdf5            # LSTM model weights
│   ├── xlstm_history.pckl           # Training history
│   └── xlstm_weights.keras          # xLSTM model weights
├── static/
│   ├── default.css                  # Styling and animations
│   └── images/                      # Static assets
└── templates/
    ├── index.html                   # Home page
    ├── UserLogin.html              # Login interface
    ├── UserScreen.html             # Dashboard/results page
    └── Predict.html                # Data upload interface
```

## Installation

### Prerequisites
- Python 3.7+
- pip package manager
- MySQL database (optional, for extended functionality)

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd UrbanParkingDemand
   ```

2. **Install dependencies**
   ```bash
   pip install flask tensorflow keras scikit-learn pandas numpy pymysql matplotlib seaborn
   ```

3. **Database Setup (Optional)**
   - Install MySQL
   - Create database and configure connection in Main.py

4. **Run the Application**
   ```bash
   python Main.py
   ```

5. **Access the Application**
   - Open browser and navigate to `http://localhost:5000`
   - Login with credentials: `admin` / `admin`

## Usage

### Web Interface
1. **Home Page**: Overview of the system and methodology
2. **Login**: Authenticate with admin credentials
3. **Upload Data**: Submit CSV file with time-series parking data
4. **View Results**: Review predicted parking demand in tabular format

### Data Format
The system expects CSV files with the following columns:
- `Date`: Timestamp in datetime format
- `Temperature`: Weather temperature data
- `Visibility`: Visibility conditions
- `Entry`: Historical parking entries (target variable)
- `Weekday`: Day of the week (0-6)

### Model Training
Use the provided Jupyter notebooks for:
- Data exploration and visualization
- Model training and hyperparameter tuning
- Performance evaluation and comparison

## Model Architecture

The xLSTM-Informer model consists of:

1. **Convolutional Layer**: Feature extraction from input sequences
2. **Attention Mechanism**: Informer attention for long-range dependencies
3. **Extended LSTM**: Enhanced long-short term memory processing
4. **Bidirectional GRU**: Feature optimization from both directions
5. **Dense Layers**: Final prediction output

## Performance Metrics

The model is evaluated using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Mean Absolute Percentage Error (MAPE)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Based on research in deep learning for time-series forecasting
- Utilizes open-source libraries and frameworks
- Inspired by advancements in urban mobility and smart city technologies</content>
<filePath>README.md
