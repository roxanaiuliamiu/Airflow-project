import os
import json
import requests
import pandas as pd
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models import Variable

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from joblib import dump

# ============================================================
# CONFIGURATION
# ============================================================
API_KEY = "d42660f20114360b50473f89b99cf853"  
RAW_FILES_DIR = "/app/raw_files"
CLEAN_DATA_DIR = "/app/clean_data"


# ============================================================
# TASK 1: Fetch weather data from OpenWeatherMap
# ============================================================
def fetch_weather_data():
    cities = Variable.get("cities", deserialize_json=True)
    all_data = []

    for city in cities:
        url = (
            f"https://api.openweathermap.org/data/2.5/weather"
            f"?q={city}&appid={API_KEY}"
        )
        response = requests.get(url)
        if response.status_code == 200:
            all_data.append(response.json())
        else:
            print(f"Failed to fetch data for {city}: {response.status_code}")

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    filename = os.path.join(RAW_FILES_DIR, f"{now}.json")

    with open(filename, "w") as f:
        json.dump(all_data, f, indent=4)

    print(f"Data saved to {filename}")


# ============================================================
# TASKS 2 & 3: Transform raw JSON into CSV
# ============================================================
def transform_data_into_csv(n_files=None, filename="data.csv"):
    parent_folder = RAW_FILES_DIR
    files = sorted(os.listdir(parent_folder), reverse=True)

    if n_files:
        files = files[:n_files]

    dfs = []

    for f in files:
        with open(os.path.join(parent_folder, f), "r") as file:
            data_temp = json.load(file)
        for data_city in data_temp:
            dfs.append(
                {
                    "temperature": data_city["main"]["temp"],
                    "city": data_city["name"],
                    "pression": data_city["main"]["pressure"],
                    "date": f.split(".")[0],
                }
            )

    df = pd.DataFrame(dfs)
    print("\n", df.head(10))
    df.to_csv(os.path.join(CLEAN_DATA_DIR, filename), index=False)


def transform_data_last_20():
    transform_data_into_csv(n_files=20, filename="data.csv")


def transform_data_all():
    transform_data_into_csv(n_files=None, filename="fulldata.csv")


# ============================================================
# TASKS 4 & 5: Train models, select best, save
# ============================================================
def prepare_data(path_to_data=None):
    if path_to_data is None:
        path_to_data = os.path.join(CLEAN_DATA_DIR, "fulldata.csv")

    df = pd.read_csv(path_to_data)
    df = df.sort_values(["city", "date"], ascending=True)

    dfs = []

    for c in df["city"].unique():
        df_temp = df[df["city"] == c].copy()

        # creating target
        df_temp.loc[:, "target"] = df_temp["temperature"].shift(1)

        # creating features
        for i in range(1, 10):
            df_temp.loc[:, f"temp_m-{i}"] = df_temp["temperature"].shift(-i)

        df_temp = df_temp.dropna()
        dfs.append(df_temp)

    df_final = pd.concat(dfs, axis=0, ignore_index=False)
    df_final = df_final.drop(["date"], axis=1)
    df_final = pd.get_dummies(df_final)

    features = df_final.drop(["target"], axis=1)
    target = df_final["target"]

    return features, target


def compute_model_score(model, X, y):
    cross_validation = cross_val_score(
        model, X, y, cv=3, scoring="neg_mean_squared_error"
    )
    model_score = cross_validation.mean()
    return model_score


def train_and_save_model(model, X, y, path_to_model="/app/clean_data/best_model.pickle"):
    model.fit(X, y)
    print(str(model), "saved at", path_to_model)
    dump(model, path_to_model)


# --- Task 4.1: Train LinearRegression ---
def train_linear_regression(**context):
    X, y = prepare_data()
    score = compute_model_score(LinearRegression(), X, y)
    print(f"LinearRegression score: {score}")
    # Push score via XCom
    context["ti"].xcom_push(key="score_lr", value=score)


# --- Task 4.2: Train DecisionTreeRegressor ---
def train_decision_tree(**context):
    X, y = prepare_data()
    score = compute_model_score(DecisionTreeRegressor(), X, y)
    print(f"DecisionTreeRegressor score: {score}")
    context["ti"].xcom_push(key="score_dt", value=score)


# --- Task 4.3: Train RandomForestRegressor ---
def train_random_forest(**context):
    X, y = prepare_data()
    score = compute_model_score(RandomForestRegressor(), X, y)
    print(f"RandomForestRegressor score: {score}")
    context["ti"].xcom_push(key="score_rf", value=score)


# --- Task 5: Select best model and save ---
def select_best_model(**context):
    ti = context["ti"]

    score_lr = ti.xcom_pull(task_ids="train_linear_regression", key="score_lr")
    score_dt = ti.xcom_pull(task_ids="train_decision_tree", key="score_dt")
    score_rf = ti.xcom_pull(task_ids="train_random_forest", key="score_rf")

    print(f"Scores -> LR: {score_lr}, DT: {score_dt}, RF: {score_rf}")

    # neg_mean_squared_error: closer to 0 is better (less negative = better)
    best_score = max(score_lr, score_dt, score_rf)

    X, y = prepare_data()

    if best_score == score_lr:
        print("Best model: LinearRegression")
        train_and_save_model(LinearRegression(), X, y)
    elif best_score == score_dt:
        print("Best model: DecisionTreeRegressor")
        train_and_save_model(DecisionTreeRegressor(), X, y)
    else:
        print("Best model: RandomForestRegressor")
        train_and_save_model(RandomForestRegressor(), X, y)


# ============================================================
# DAG DEFINITION
# ============================================================
with DAG(
    dag_id="weather_dag",
    schedule_interval="* * * * *",   # Every minute
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["weather"],
) as dag:

    # Task 1: Fetch weather data
    task_1 = PythonOperator(
        task_id="fetch_weather_data",
        python_callable=fetch_weather_data,
    )

    # Task 2: Transform last 20 files into data.csv
    task_2 = PythonOperator(
        task_id="transform_data_last_20",
        python_callable=transform_data_last_20,
    )

    # Task 3: Transform all files into fulldata.csv
    task_3 = PythonOperator(
        task_id="transform_data_all",
        python_callable=transform_data_all,
    )

    # Task 4.1: Train LinearRegression
    task_4a = PythonOperator(
        task_id="train_linear_regression",
        python_callable=train_linear_regression,
    )

    # Task 4.2: Train DecisionTreeRegressor
    task_4b = PythonOperator(
        task_id="train_decision_tree",
        python_callable=train_decision_tree,
    )

    # Task 4.3: Train RandomForestRegressor
    task_4c = PythonOperator(
        task_id="train_random_forest",
        python_callable=train_random_forest,
    )

    # Task 5: Select best model and save
    task_5 = PythonOperator(
        task_id="select_best_model",
        python_callable=select_best_model,
    )


    task_1 >> [task_2, task_3]
    task_3 >> [task_4a, task_4b, task_4c]
    [task_4a, task_4b, task_4c] >> task_5
