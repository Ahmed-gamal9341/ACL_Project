from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from groq import APIError, Groq
from neo4j import GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError


def get_points(driver_id, year):
    settings = st.secrets["neo4j"]
    with GraphDatabase.driver(
        settings["uri"], auth=(settings["username"], settings["password"])
    ) as driver:
        with driver.session(database=settings.get("database")) as session:
            record = session.run(
                """
                MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)
                      -[:FOR_RACE]->(:Race {year: $year})
                RETURN d.forename + ' ' + d.surname AS driver,
                       sum(r.points) AS points
                """,
                driver_id=driver_id,
                year=year,
            ).single()
            return record.data() if record else None


def show_graph():
    st.write("How many Grand Prix points did Lewis Hamilton score in 2021?")

    if st.button("Check Hamilton’s points"):
        try:
            result = get_points(driver_id=1, year=2021)
        except (KeyError, FileNotFoundError):
            st.error("Check the [neo4j] settings in .streamlit/secrets.toml.")
            st.stop()
        except (DriverError, Neo4jError):
            st.error("Neo4j query failed. Check the running instance, URI, credentials, and database.")
            st.stop()

        if result is None:
            st.info("The connected graph has no matching results for Hamilton in 2021.")
            st.stop()

        st.metric("2021 Grand Prix points", result["points"])
        facts = (
            f"{result['driver']} scored {result['points']} Grand Prix points in 2021, "
            "excluding sprint points."
        )

        try:
            client = Groq(api_key=st.secrets["GROQ_API_KEY"])
            response = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {"role": "system", "content": "Answer in one sentence using only the retrieved facts. Preserve the number and scope."},
                    {"role": "user", "content": f"How many Grand Prix points did Hamilton score in 2021?\nRetrieved facts: {facts}"},
                ],
            )
            st.write(response.choices[0].message.content or facts)
        except (APIError, KeyError, FileNotFoundError):
            st.error("API connection error")
            st.write(facts)


MODEL_FILE = Path(__file__).parent / "models" / "podium_model.joblib"

# Defaults reproduce the complete M1 example for Verstappen, 2023 round 10.
FIELDS = {
    "grid": ("Starting grid position", 1, 1, 24),
    "quali_position": ("Qualifying position", 1, 1, 24),
    "driver_points_before": ("Driver points before the race", 229.0, 0.0, None),
    "driver_rank_before": ("Driver rank before the race", 1, 1, None),
    "constructor_points_before": ("Constructor points before the race", 377.0, 0.0, None),
    "constructor_rank_before": ("Constructor rank before the race", 1, 1, None),
    "driver_form": ("Driver podium rate over recent starts", 1.0, 0.0, 1.0),
    "constructor_form": ("Constructor podiums per recent race", 1.4, 0.0, 2.0),
}


def explain_prediction(pipeline, row, probability):
    import numpy as np
    import shap

    prep = pipeline.named_steps["prep"]
    forest = pipeline.named_steps["model"]
    class_index = list(forest.classes_).index(1)
    values = shap.TreeExplainer(forest).shap_values(prep.transform(row))
    if isinstance(values, list):
        impact = values[class_index][0]
    else:
        impact = np.asarray(values)[0, :, class_index]
    changes = pd.Series(100 * impact, index=row.columns)
    changes.index = [FIELDS[key][0] for key in changes.index]
    st.subheader("What influenced this prediction?")
    st.caption("Change from the forest’s baseline, in percentage points.")
    st.bar_chart(changes.rename("Percentage points"), horizontal=True)
    facts = "\n".join(f"{name}: {value:+.2f} percentage points"
                      for name, value in changes.items())
    try:
        response = Groq(api_key=st.secrets["GROQ_API_KEY"]).chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": (
                f"Predicted podium probability: {probability:.1%}. "
                f"Feature values: {row.iloc[0].to_dict()}. Local SHAP shifts:\n{facts}\n"
                "Explain the strongest upward and downward shifts present in two sentences "
                "for an F1 fan. Quote the units. Use only these data and avoid causal claims."
            )}],
        )
        st.write(response.choices[0].message.content or facts)
    except (APIError, KeyError, FileNotFoundError):
        st.error("API connection error")
        st.text(facts)


def show_prediction():
    st.header("Podium prediction")
    st.caption("Defaults are Verstappen’s pre-race inputs for 2023 round 10. Edit them to score another scenario.")
    available = MODEL_FILE.is_file()
    if not available:
        st.info("To enable Predict, place the fitted M1 export in models/podium_model.joblib.")
    with st.form("prediction_inputs"):
        columns = st.columns(2)
        inputs = {}
        for i, (key, (label, default, low, high)) in enumerate(FIELDS.items()):
            inputs[key] = columns[i % 2].number_input(
                label, min_value=low, max_value=high, value=default,
                step=1 if isinstance(default, int) else 0.01,
            )
        submitted = st.form_submit_button("Predict podium", disabled=not available)
    if not submitted:
        return
    try:
        bundle = joblib.load(MODEL_FILE)
        pipeline = bundle["pipeline"]
        row = pd.DataFrame([{key: inputs[key] for key in bundle["features"]}])
        if row.isna().any().any():
            st.error("Enter a value for each pre-race feature.")
            return
        index = list(pipeline.classes_).index(1)
        probability = float(pipeline.predict_proba(row)[0, index])
        threshold = float(bundle["threshold"])
    except (ImportError, KeyError, ValueError, AttributeError, OSError, EOFError) as error:
        st.error(f"Could not score the M1 bundle. Check the export and scikit-learn version. {error}")
        return
    st.metric("Podium probability", f"{probability:.1%}")
    st.write("Predicted class:", "Podium" if probability >= threshold else "No podium")
    st.caption(f"M1 decision threshold: {threshold:.3f}")
    if all(inputs[key] == spec[1] for key, spec in FIELDS.items()):
        st.write("Historical comparison: Verstappen finished P1 in the notebook example.")
    try:
        explain_prediction(pipeline, row, probability)
    except ImportError:
        st.info("Install shap in the project environment to see the local explanation.")


st.title("F1 Milestone 3")
view = st.radio("View", ["F1 graph lookup", "Podium prediction"], horizontal=True)
if view == "Podium prediction":
    show_prediction()
else:
    show_graph()
