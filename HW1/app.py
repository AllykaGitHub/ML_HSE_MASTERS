import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
# import seaborn as sns
from pathlib import Path

path = Path(__file__).parent

with open(path / 'model.pickle', 'rb') as file:
    model_data = pickle.load(file)

model = model_data['model']
columns = model_data['columns']
df = pd.read_csv(path / 'cars_train.csv')

st.title('Предсказание стоимости автомобиля')

st.header('Анализ данных')

fig, ax = plt.subplots()
ax.hist(df['selling_price'], bins=40)
ax.set_xlabel('Стоимость автомобиля')
ax.set_ylabel('Количество автомобилей')
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots()
ax.scatter(df['max_power'], df['selling_price'], alpha=0.5)
ax.set_xlabel('Мощность двигателя')
ax.set_ylabel('Стоимость автомобиля')
st.pyplot(fig)
plt.close(fig)

corr = df.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)

ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))

ax.set_xticklabels(corr.columns, rotation=45, ha='right')
ax.set_yticklabels(corr.columns)

for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center')

fig.colorbar(im)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.header('Характеристики автомобиля')

year = st.number_input('Год выпуска', 1990, 2026, 2015)
km_driven = st.number_input('Пробег', min_value=0, value=50000)
mileage = st.number_input('Экономичность расхода топлива', min_value=0.0, value=20.0)
engine = st.number_input('Объём двигателя', min_value=1, value=1500)
max_power = st.number_input('Мощность двигателя', min_value=1.0, value=100.0)
seats = st.selectbox('Количество мест', sorted(df['seats'].unique()))

fuel = st.selectbox('Тип топлива', sorted(df['fuel'].unique()))
seller_type = st.selectbox('Тип продавца', sorted(df['seller_type'].unique()))
transmission = st.selectbox('Коробка передач', sorted(df['transmission'].unique()))
owner = st.selectbox('Количество владельцев', sorted(df['owner'].unique()))

if st.button('Предсказать стоимость'):
    car = pd.DataFrame([{
        'year': year,
        'km_driven': km_driven,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner
    }])

    for col in model_data['cat_columns']:
        car[col] = pd.Categorical(car[col], categories=sorted(df[col].unique()))

    car = pd.get_dummies(car, columns=model_data['cat_columns'], drop_first=True)
    car = car.reindex(columns=columns, fill_value=0)

    prediction = model.predict(car)[0]

    st.metric('Предсказанная стоимость', f'{prediction:,.0f}')

st.header('Коэффициенты модели')

coef = pd.Series(model.coef_, index=columns).sort_values()

fig, ax = plt.subplots(figsize=(10, 8))
coef.plot(kind='barh', ax=ax)
ax.set_xlabel('Значение коэффициента')
st.pyplot(fig)