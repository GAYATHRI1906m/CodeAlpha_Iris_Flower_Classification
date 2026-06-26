import joblib

def predict_species():

    model = joblib.load(
        "models/model.pkl"
    )

    print("\nEnter Flower Measurements")

    sl = float(input("Sepal Length: "))
    sw = float(input("Sepal Width: "))
    pl = float(input("Petal Length: "))
    pw = float(input("Petal Width: "))

    prediction = model.predict(
        [[sl, sw, pl, pw]]
    )[0]

    species = {
        0: "Iris-setosa",
        1: "Iris-versicolor",
        2: "Iris-virginica"
    }

    print(
        "\nPredicted Species:",
        species[prediction]
    )