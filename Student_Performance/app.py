from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load Model and Encoders
model = pickle.load(open("model (1).pkl", "rb"))
ohe = pickle.load(open("onehot_encoder.pkl", "rb"))
oe = pickle.load(open("ordinal_encoder.pkl", "rb"))


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        # Get data from form
        gender = request.form["gender"]
        race = request.form["race"]
        parent_education = request.form["parent_education"]
        lunch = request.form["lunch"]
        test_prep = request.form["test_prep"]
        reading_score = float(request.form["reading_score"])
        writing_score = float(request.form["writing_score"])

        # Create Input DataFrame
        input_df = pd.DataFrame({
            "gender": [gender],
            "race/ethnicity": [race],
            "parental level of education": [parent_education],
            "lunch": [lunch],
            "test preparation course": [test_prep],
            "reading score": [reading_score],
            "writing score": [writing_score]
        })

        # Ordinal Encoding
        input_df["parental level of education"] = oe.transform(
            input_df[["parental level of education"]]
        )

        # One Hot Encoding
        encoded = ohe.transform(
            input_df[
                [
                    "gender",
                    "race/ethnicity",
                    "lunch",
                    "test preparation course"
                ]
            ]
        )

        encoded_columns = ohe.get_feature_names_out(
            [
                "gender",
                "race/ethnicity",
                "lunch",
                "test preparation course"
            ]
        )

        # Create Final DataFrame
        final_data = pd.DataFrame(
            np.hstack(
                (
                    input_df[
                        [
                            "parental level of education",
                            "reading score",
                            "writing score"
                        ]
                    ].values,
                    encoded
                )
            ),
            columns=[
                "parental level of education",
                "reading score",
                "writing score"
            ] + list(encoded_columns)
        )

        # Prediction
        prediction = model.predict(final_data)[0]

    return render_template(
        "index.html",
        prediction=round(prediction, 2) if prediction is not None else None
    )


if __name__ == "__main__":
    app.run(debug=True)

