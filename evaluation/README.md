# Milestone 3 evaluation

Extract the evaluation folder beside the current F1 Race Desk app.py. Run the commands
from the project root, in the same Python environment used by Streamlit. Start Neo4j,
and make sure the app's .streamlit/secrets.toml and models/podium_model.joblib are present.

```powershell
.\.venv\Scripts\python.exe .\evaluation\evaluate.py intent
.\.venv\Scripts\python.exe .\evaluation\evaluate.py qa
.\.venv\Scripts\python.exe .\evaluation\evaluate.py prediction
.\.venv\Scripts\python.exe .\evaluation\evaluate.py ratings
```

Each stage writes its outputs in evaluation/results. The QA stage fetches live gold rows
from the labelled template and canonical entity wording, then evaluates routing separately.
All six answer conditions reuse the same evidence for each QA item. The prediction stage
scores five historical cases and sends the same SHAP explanation context to all three models.
If the predicted classes lack variety, add a candidate case and rerun the prediction stage.
The ratings stage prints each item and exports a sheet for both reviewers.

For analysis, use 1 and 0 for correct, faithful, refusal_correct and explanation_fidelity.
Leave an inapplicable or unreviewed cell blank. Fluency is an integer from 1 to 5, and causal
flags are Y or N. Rate the actual LLM answers and record API failures separately. App refusals
are marked explicitly. Record their success as a property of the deployed route.

After entering the factual and fidelity scores, run
`python evaluation/evaluate.py summary` to compute the means, scored denominators,
error counts and app-level refusal rate.

Keep baseline exports in a separate directory before rerunning a stage. The runner overwrites
results for that stage. Use the same cases and model IDs when measuring an improvement.
