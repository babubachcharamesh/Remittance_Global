# 💸 REMITTANCE WORLD: Global Money Flows Visualization Platform

A comprehensive, interactive web application for exploring global remittance data (1970-2024) with stunning visualizations, AI-powered insights, and predictive analytics.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_svg?color=ff4b4b)](https://remittance-world.streamlit.app/)

## 🌟 Key Features

- **🏠 Home Dashboard**: High-level overview of global remittance trends and key performance indicators.
- **🌍 Global Explorer**: Interactive 3D choropleth maps and regional analysis.
- **📊 Country Deep Dive**: Comprehensive analysis of individual country profiles with historical trends.
- **🔮 Future Predictor**: AI-powered forecasting using polynomial regression models (Scikit-Learn).
- **🌐 Regional Analysis**: Comparative analysis of remittance flows across global regions.
- **💡 Smart Insights**: Automated discovery of growth patterns and market volatility.
- **📥 Data Export**: Customizable data export for research and further analysis.

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- `pip` or `uv` package manager

### Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/Remittance_World.git
   cd Remittance_World
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   streamlit run main.py
   ```

## 🛠️ Technology Stack

- **Core**: Python
- **Web Framework**: [Streamlit](https://streamlit.io/)
- **Visualizations**: [Plotly](https://plotly.com/python/)
- **Data Processing**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/)
- **Data Source**: [World Bank Remittances Database](https://www.worldbank.org/en/topic/migrationremittancesdiasporaissues/brief/migration-remittances-data)

## 📁 Project Structure

```bash
Remittance_World/
├── main.py                # Main application logic
├── Remmitance_World.xlsx  # Dataset (Years 1970-2024)
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

## ☁️ Deployment on Streamlit Cloud

To deploy this app on Streamlit Cloud:

1. Push your code to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/).
3. Connect your GitHub account and select this repository.
4. Set the main file path to `main.py`.
5. Click **Deploy!**

## 📝 License

This project is for educational and research purposes. Data provided by the World Bank.

---
*Created with ❤️ for Global Economic Transparency.*
