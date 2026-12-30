import pandas as pd
import numpy as np
import seaborn as sns
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.subplots as sp
import plotly.graph_objects as go
import sort_dataframeby_monthorweek as sd
from sklearn.linear_model import Lasso
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# Read data
df = pd.read_csv('hotel_bookings.csv')
df.drop(['agent', 'company'], axis=1, inplace=True)
df['country'].fillna(df['country'].value_counts().index[0], inplace=True)
df.fillna(0, inplace=True)

# Data cleaning
filter1 = (df['children'] == 0) & (df['adults'] == 0) & (df['babies'] == 0)
data = df[~filter1]

color_scale = "plasma"  # You can change this to any other color scale you prefer

#------------------------------- Spatial analysis-----------------------------------
country_wise_data = data[data['is_canceled'] == 0]['country'].value_counts().reset_index()
country_wise_data.columns = ['country', 'no_of_guests']
map_guest = px.choropleth(country_wise_data,
    locations=country_wise_data['country'],
    color=country_wise_data['no_of_guests'],
    hover_name=country_wise_data['country'],
    title='Home Country of Guests',
    color_continuous_scale=color_scale
)

map_guest.update_geos(
    visible=False,
    showcoastlines=False,
    showland=False
)
st.plotly_chart(map_guest)

#------------------------------- Price analysis---------------------------------
data2 = data[data['is_canceled'] == 0]
fig = px.box(data2, x='reserved_room_type', y='adr', color='hotel',
    title='Price of Room Types per Night and Person',
    labels={'reserved_room_type': 'Room Types', 'adr': 'Price (EUR)'}
)
st.plotly_chart(fig)

#--------------------- Analyze the busiest month-------------
# Create separate DataFrames for Resort Guests and City Guests
data_resort = data[(data['hotel'] == 'Resort Hotel') & (data['is_canceled'] == 0)]
data_city = data[(data['hotel'] == 'City Hotel') & (data['is_canceled'] == 0)]

rush_resort = data_resort['arrival_date_month'].value_counts().reset_index()
rush_resort.columns = ['month', 'no_of_guests_resort']

rush_city = data_city['arrival_date_month'].value_counts().reset_index()
rush_city.columns = ['month', 'no_of_guests_city']

final_rush = rush_resort.merge(rush_city, on='month')
final_rush = sd.Sort_Dataframeby_Month(final_rush, 'month')

# Create subplots with two rows and one column
fig_rush = go.Figure()

# Add the first line trace for Resort Guests
fig_rush.add_trace(go.Scatter(x=final_rush['month'], y=final_rush['no_of_guests_resort'], name='Resort Guests'))

# Add the second line trace for City Guests
fig_rush.add_trace(go.Scatter(x=final_rush['month'], y=final_rush['no_of_guests_city'], name='City Guests'))

# Update the layout of the figure
fig_rush.update_layout(title='Guests Analysis by Month', xaxis_title='Month', yaxis_title='Number of Guests')

st.plotly_chart(fig_rush)


#------------------------------- Analyze the ADR by month---------------------------------------
data = sd.Sort_Dataframeby_Month(data, 'arrival_date_month')
fig_adr = px.bar(data, x='arrival_date_month', y='adr', color='is_canceled',
    title='Average Daily Rate (ADR) per Month',
    labels={'arrival_date_month': 'Month', 'adr': 'Average Daily Rate (ADR)'},
    color_discrete_map={0: 'blue', 1: 'red'}
)
st.plotly_chart(fig_adr)

# ---------------------------Analyze weekdays and weekends------------------------------
def week_function(row):
    if row['stays_in_weekend_nights'] > 0 and row['stays_in_week_nights'] == 0:
        return 'stay_just_weekend'
    elif row['stays_in_weekend_nights'] == 0 and row['stays_in_week_nights'] > 0:
        return 'stay_just_weekdays'
    elif row['stays_in_weekend_nights'] > 0 and row['stays_in_week_nights'] > 0:
        return 'stay_both_weekdays_weekends'
    else:
        return 'undefined_data'

data['weekend_or_weekday'] = data.apply(week_function, axis=1)
group_data = data.groupby(['arrival_date_month', 'weekend_or_weekday']).size().unstack().reset_index()
sorted_data = sd.Sort_Dataframeby_Month(group_data, 'arrival_date_month')
sorted_data.set_index('arrival_date_month', inplace=True)
# fig_weekdays_weekends = sorted_data.plot(kind='bar', stacked=True, figsize=(15, 10))
# st.plotly_chart(fig_weekdays_weekends)
fig_weekdays_weekends = px.bar(
    sorted_data,
    x=sorted_data.index,  # Set the x parameter to the index column
    y=['stay_both_weekdays_weekends', 'stay_just_weekdays', 'stay_just_weekend', 'undefined_data'],
    labels={'x': 'Month'},
    title='Weekdays and Weekends Analysis'
)

# Use st.plotly_chart to display the figure
st.plotly_chart(fig_weekdays_weekends)