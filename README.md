# F1 Race Desk — Milestone 3

F1 Race Desk is a Streamlit app for historical Formula 1 questions and pre-race podium predictions. Both paths use the Milestone 2 Neo4j knowledge graph. The Milestone 3 app queries the **unchanged Milestone 2 graph schema** through read-only, parameterized Cypher templates.

## Run the app

Run the commands in Windows PowerShell from the project root. Start the Neo4j instance that contains the Milestone 2 graph.

1. Create a Python environment if the project does not already have one. Use the same scikit-learn version that produced the saved Milestone 1 model.

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install streamlit neo4j groq pandas numpy joblib scikit-learn shap graphviz
   ```

2. If the graph is already populated, use that database. For a fresh database, extract the Milestone 2 CSVs and `Create_kg.py` into the same folder. Create a local `config.txt` next to the importer with the keys below. Adjust the path in the command to match the extracted folder.

   ```text
   URI=bolt://localhost:7687
   USERNAME=neo4j
   PASSWORD=YOUR_LOCAL_NEO4J_PASSWORD
   DATABASE=neo4j
   ```

   ```powershell
   .\.venv\Scripts\python.exe ".\f1 dataset\Create_kg.py"
   ```

3. Create `.streamlit/secrets.toml` in the project root. Keep these credentials and the importer's configuration local. Use the Neo4j URI and database for your instance.

   ```toml
   GROQ_API_KEY = "YOUR_GROQ_API_KEY"

   [neo4j]
   uri = "bolt://localhost:7687"
   username = "neo4j"
   password = "YOUR_LOCAL_NEO4J_PASSWORD"
   database = "neo4j"
   ```

4. Put the fitted Milestone 1 export at `models/podium_model.joblib`. The bundle contains `pipeline`, `features`, and `threshold`. Its pipeline includes the fitted steps named `prep` and `model`. If you need to rebuild the export, run the Milestone 1 notebook with its original training inputs and export the fitted Random Forest, feature order and validation threshold after training. Run the following from a notebook whose working directory is the project root.

   ```python
   from pathlib import Path
   import joblib

   model_dir = Path("models")
   model_dir.mkdir(exist_ok=True)
   joblib.dump(
       {
           "pipeline": final_model,
           "features": list(FEATURES),
           "threshold": float(thresholds["Random Forest"]),
       },
       model_dir / "podium_model.joblib",
   )
   ```

5. Start Streamlit and open the local URL printed in PowerShell.

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run .\app.py
   ```

## Chat, retrieval and refusal

The chat normalizes the question, classifies the intent, and resolves driver, constructor, race, circuit and season entities. The rule-based classifier is the deployed default. The neural classifier is selectable for comparison. Clarification turns ask for missing or ambiguous entities. A follow-up can reuse the previous intent and entities, and the interface exposes the classifier trace, retrieval trace and session log.

Historical questions cover driver season points and wins, driver and constructor podium counts, primary-constructor changes, teammate head-to-head results, race podiums, circuit race history, grid gains, and fastest recorded pit stops. The graph returns the evidence for an answer. The selected Groq models receive the same rows and scope. The **Evaluation** view supports a three-model comparison with zero-shot and few-shot prompts.

The app refuses questions outside the implemented templates, such as salaries, weather, fantasy advice, sprint results, penalty points and career points. A recognized query with an empty result shows a no-data message. Missing or ambiguous entities prompt clarification. If an answer-model call fails after retrieval, the app can display the graph facts directly.

## Pre-race features

A graph-backed prediction identifies the driver, constructor and race in the same Neo4j database used by chat. The form also accepts manual values. Chat-supplied feature values take priority over historical prefill, and example defaults are labeled when used. All manual fields are checked for numeric limits and required whole-number positions and ranks.

| Feature | How historical prefill is computed |
| --- | --- |
| Starting grid position | Positive grid position recorded for the scored race, after grid changes. |
| Qualifying position | Official qualifying rank recorded for the scored race. |
| Driver points before the race | Sum of the driver's Grand Prix result points from the same season through the previous round. |
| Driver rank before the race | Rank on those points, with tied point totals ordered by countback on recorded finishing positions. |
| Constructor points before the race | Sum of the constructor's Grand Prix result points across its cars through the previous round. |
| Constructor rank before the race | Rank on those constructor points, with tied point totals ordered by countback on recorded finishing positions. |
| Driver recent form | Podium finishes divided by starts over the driver's last up to five Grand Prix starts earlier that season. |
| Constructor recent form | Mean number of podium finishes per race over the constructor's last up to five Grand Prix appearances earlier that season. |

Grid and qualifying are known before the race. Standings and form use earlier races. Historical prefill uses Grand Prix points and excludes sprints. At a season opener the points values start at zero and ranks or recent form may require manual input. The fitted pipeline returns a podium probability and compares it with the saved validation threshold. Actual finish is displayed separately when available. Local SHAP contributions and earlier circuit facts support the explanation.
