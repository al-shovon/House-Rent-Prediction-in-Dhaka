import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Dhaka House Rent Predictor', page_icon='🏠')


@st.cache_resource
def load_models():
    rent_model = joblib.load('models/rent_model.pkl')
    locations = joblib.load('models/locations.pkl')
    return rent_model, locations


rent_model, locations = load_models()

st.title('Dhaka House Rent Predictor')
st.write('Enter the flat details to estimate the monthly rent.')

location = st.selectbox('Location', locations, index=locations.index('Mirpur') if 'Mirpur' in locations else 0)
area = st.number_input('Area (sqft)', min_value=200, max_value=4000, value=1000, step=50)
col1, col2 = st.columns(2)
bed = col1.number_input('Bedrooms', min_value=1, max_value=6, value=2)
bath = col2.number_input('Bathrooms', min_value=1, max_value=6, value=2)

if st.button('Predict Rent'):
    house = pd.DataFrame([{'location': location, 'area': area, 'bed': bed, 'bath': bath}])
    house['area_per_room'] = house['area'] / (house['bed'] + house['bath'])
    house = house[['location', 'area', 'bed', 'bath', 'area_per_room']]

    rent = rent_model.predict(house)[0]

    if rent <= 15000:
        category = 'Low'
    elif rent <= 25000:
        category = 'Medium'
    else:
        category = 'High'

    st.metric('Estimated Monthly Rent', f'Tk {rent:,.0f}')
    st.write('Rent category:', category)
    st.caption('Low: up to Tk 15,000 | Medium: Tk 15,000 to 25,000 | High: above Tk 25,000')
