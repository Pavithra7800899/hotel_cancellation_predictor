🏨 Hotel Booking Cancellation Predictor

An end-to-end machine learning web application built with Scikit-Learn and Streamlit to predict whether a hotel reservation is likely to be canceled or honored based on booking details.
🔗 Live Demo: Hotel Cancellation Predictor on Streamlit

📌 Project Overview

Hotel booking cancellations significantly impact revenue management and room allocation. This application allows hotel managers and analysts to evaluate cancellation risk in real time using historical booking patterns, lead time, deposit type, customer history, and stay details.

Key Features

• Single Booking Prediction: Interactive form covering 29 booking attributes (hotel type, lead time, arrival date, guests, room type, deposit type, ADR, and special requests) for instant risk assessment.
• Batch CSV Prediction: Upload a CSV file containing multiple booking records to generate bulk cancellation predictions at once.
• End-to-End ML Pipeline: Uses a serialized preprocessing and classification pipeline (model_pipeline.pkl) to ensure consistent data transformation between training and live inference.

🛠️ Tech Stack

• Language: Python 3.11
• Machine Learning & Data Processing: Scikit-Learn, Pandas, NumPy, Joblib
• Web Framework & Deployment: Streamlit, Streamlit Community Cloud

📂 Project Structure

Show Code
Download diagram SVG

🚀 Run Locally

1. Clone the repository:bash
git clone https://github.com/pavithra7800899/hotel_cancellation_predictor.git
cd hotel_cancellation_predictor
Use code with caution.
2. Create and activate a virtual environment:bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
Use code with caution.
3. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
4. Launch the Streamlit app:bash
streamlit run app.py
Use code with caution.

📊 Input Features

The model evaluates 29 features across four main categories:
• Booking & Stay Details: hotel, lead_time, arrival_date_year, arrival_date_month, arrival_date_week_number, arrival_date_day_of_month, stays_in_weekend_nights, stays_in_week_nights
• Guest & Room Information: adults, children, babies, meal, country, reserved_room_type, assigned_room_type, required_car_parking_spaces, total_of_special_requests
• Channel & Pricing: market_segment, distribution_channel, deposit_type, agent, company, customer_type, adr
• Customer History: is_repeated_guest, previous_cancellations, previous_bookings_not_canceled, booking_changes, days_in_waiting_list
