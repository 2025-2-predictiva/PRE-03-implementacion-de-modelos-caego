import linear_regression
import pandas as pd

def main():

    # Load dataset
    data = pd.read_csv("files/input/data.csv")
    X = data[["x1", "x2"]].values
    y = data["y"].values

    # fit the model
    model = linear_regression.LinearRegression()
    model.fit(X, y)

    #make predictions
    predictions = model.predict(X)

    for y_true, y_pred in zip(y, predictions):
        print(f"{y_true:8.4f}, {y_pred:8.4f}")

if __name__ == "__main__":
    main()