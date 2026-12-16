import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1 Загрузка csv
df = pd.read_csv("insurance.csv")

# 2 Подключение к базе
conn = sqlite3.connect("insurance.db")

# 3 Загрузка в SQL
df.to_sql("insurance", conn, if_exists="replace", index=False)

# 4 Достаём данные
query = """
    SELECT * FROM insurance
"""
df_avg = pd.read_sql(query, conn)
df_avg["sex"] = df_avg["sex"].map({"female": 0, "male": 1})
df_avg["smoker"] = df_avg["smoker"].map({"no": 0, "yes": 1})
df_avg["region"] = df_avg["region"].map(
    {"southwest": 0, "southeast": 1, "northwest": 2, "northeast": 3}
)

# 5 Сплитуем данные
X = df_avg.drop(columns=["charges"])
y = df_avg["charges"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 6 Обучаем модель
model = RandomForestRegressor(random_state=42, max_depth=5)
model.fit(X_train, y_train)

features_importance = pd.DataFrame(
    {"Признак": X.columns, "Важность": model.feature_importances_}
)
features_importance = features_importance.sort_values(by="Важность", ascending=False)
features_importance = features_importance.set_index("Признак")
features_importance.plot(kind="barh")
plt.tight_layout()

prediction_train = model.predict(X_train)
print(prediction_train[:5])
print(y_train.values[:5])

prediction_test = model.predict(X_test)
print(prediction_test[:5])
print(y_test.values[:5])

mae = mean_absolute_error(y_test, prediction_test)
print(f"Средняя ошибка -  {mae:.2f} долларов")
plt.show()

conn.close()
