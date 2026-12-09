"""Run from the F1 project root with its Neo4j, Groq and M1 configuration."""
import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
OUT = HERE / "results"


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    if rows:
        with (OUT / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def load_app():
    path = ROOT / "app.py"
    source = path.read_text(encoding="utf-8")
    definitions, marker, _ = source.partition("\nst.set_page_config(")
    if not marker:
        raise RuntimeError("Use the F1 Race Desk app.py supplied for Milestone 3.")
    module = {"__file__": str(path), "__name__": "f1_app"}
    exec(compile(definitions, str(path), "exec"), module)
    return module


def rate_rows(records):
    return [{**row, "rater1_fluency":"","rater2_fluency":"",
             "rater1_causal":"","rater2_causal":"","correct":"","faithful":"",
             "refusal_correct":"","explanation_fidelity":"","notes":""} for row in records]


def answer_row(case, style, reply, evidence, source):
    return {"id":case["id"],"intent":case["intent"],"question":case["question"],
            "style":style,"model":reply["model"],"source":source,
            "answer":reply["text"],"error":reply["error"] or "",
            "latency_seconds":reply.get("latency_seconds"),
            "input_tokens":reply.get("input_tokens"),"output_tokens":reply.get("output_tokens"),
            "evidence":json.dumps(evidence, ensure_ascii=False, default=str)}


def deterministic_rows(app, case, text, evidence, source):
    return [answer_row(case,"N/A",{"model":model,"text":text,"error":None},evidence,source)
            for model in app["MODELS"]]


def query_evidence(app, case, state):
    trace = app["retrieve"](state)
    return {"question":case["question"],"intent":case["intent"],"entities":state,
            "scope":app["SCOPE"][state["intent"]],"results":trace["raw_results"]}


def model_rows(app, case, evidence, styles):
    rows = []
    for style in styles:
        messages = app["answer_messages"](evidence, style)
        for model in app["MODELS"]:
            reply = app["generate_answer"](model,messages,app["json_text"](evidence["results"]))
            rows.append(answer_row(case,style,reply,evidence,"LLM"))
    return rows


def evaluate_intents(app, catalog):
    import pandas as pd
    rows = []
    for case in read("intent_questions.csv"):
        question = case["question"]
        rule = app["rule_intent"](app["normalize"](question),catalog) or "out_of_scope"
        neural, _, reply = app["classify_neural"](question)
        rows.append({**case,"rule_based":rule,"neural":neural,"neural_error":reply["error"] or ""})
    write("intent_predictions.csv", rows)
    frame = pd.DataFrame(rows)
    labels = list(app["INTENT_DESCRIPTIONS"])
    summary = []
    for column in ("rule_based","neural"):
        matrix = pd.crosstab(frame.intent,frame[column]).reindex(index=labels,columns=labels+["unsure"],fill_value=0)
        matrix.to_csv(OUT/f"{column}_confusion.csv")
        summary.append({"classifier":column,"correct":int((frame.intent==frame[column]).sum()),
                        "total":len(frame),"accuracy":(frame.intent==frame[column]).mean(),
                        "api_errors":int(frame.neural_error.ne("").sum()) if column=="neural" else 0})
    write("intent_summary.csv",summary)


def evaluate_qa(app, catalog):
    routing, answers = [], []
    for case in read("qa_cases.csv"):
        cache, pending = {}, None
        for question in (case["setup_1"],case["setup_2"]):
            if question:
                state,message = app["resolve"](question,cache,pending,catalog)
                if state and not message:
                    cache,pending = state,None
                elif state:
                    pending = state
        actual,message = app["resolve"](case["question"],cache,pending,catalog)
        actual_trace = app["retrieve"](actual) if actual and not message else None
        observed = ("refuse" if message==app["REFUSAL"] else "clarify") if message else (
            "answer" if actual_trace and actual_trace["raw_results"] else "empty")
        gold = {}
        if case["gold_question"]:
            state,reason = app["resolve"](case["gold_question"],{},None,catalog,selected_intent=case["intent"])
            if reason or not state:
                raise RuntimeError(f"{case['id']} gold entities unresolved: {reason}")
            gold = query_evidence(app,case,state)
        applicable = actual_trace is not None and bool(gold)
        same_rows = actual_trace["raw_results"]==gold["results"] if applicable else None
        routing.append({**case,"observed":observed,"observed_intent":actual["intent"] if actual else "",
                        "gold_rows":app["json_text"](gold.get("results")),
                        "observed_rows":app["json_text"](actual_trace["raw_results"] if actual_trace else None),
                        "pass":observed==case["expected"] and (same_rows if applicable else not gold)})
        if case["expected"]=="answer" and gold.get("results"):
            answers += model_rows(app,case,gold,app["PROMPT_STYLES"])
        elif case["expected"]=="refuse":
            answers += deterministic_rows(app,case,app["REFUSAL"],{},"application refusal")
    write("qa_retrieval.csv",routing)
    write("qa_model_scores.csv",rate_rows(answers))


def prediction_inputs(app, catalog, case):
    state,message = app["resolve"](case["question"],{},None,catalog,selected_intent="podium_prediction")
    if message:
        raise RuntimeError(message)
    values,actual,_ = app["prediction_prefill"](state)
    missing = sorted(set(app["FIELDS"]) - set(values))
    if missing:
        raise RuntimeError(
            f"{case['id']} graph prefill missing fields: {', '.join(missing)}. "
            "Choose a historical race with a qualifying result and earlier results "
            "for this driver and constructor in the same season."
        )
    return state, values, actual


def predict_case(app, catalog, case, *, inputs=None):
    state, values, actual = inputs if inputs is not None else prediction_inputs(app, catalog, case)
    bundle = app["joblib"].load(app["MODEL_FILE"])
    pipeline = bundle["pipeline"]
    row = app["pd"].DataFrame([values],columns=bundle["features"])
    probability = float(pipeline.predict_proba(row)[0,list(pipeline.classes_).index(1)])
    history = app["circuit_history"](state)
    captured = {}
    def capture(model,messages,fallback):
        captured.update(messages=messages,fallback=fallback)
        return {"model":model,"text":fallback,"error":None}
    fake_st = Mock(columns=lambda *a,**k:[nullcontext(),nullcontext()],expander=lambda *a,**k:nullcontext())
    with patch.dict(app, st=fake_st, circuit_history=lambda state:history,
                    log_event=lambda event:None, generate_answer=capture):
        app["explain_prediction"](pipeline,row,probability,state,app["MODELS"][0])
    if "messages" not in captured:
        raise RuntimeError(f"{case['id']} SHAP explanation unavailable")
    evidence = json.loads(captured["messages"][-1]["content"])
    answers = []
    for model in app["MODELS"]:
        reply=app["generate_answer"](model,captured["messages"],captured["fallback"])
        answers.append(answer_row(case,"Explanation",reply,evidence,"LLM"))
    score={"id":case["id"],"question":case["question"],"probability":probability,
           "threshold":bundle["threshold"],"predicted_class":"podium" if probability>=bundle["threshold"] else "non-podium",
           "actual_finish":actual}
    return score,answers


def evaluate_prediction(app,catalog):
    scores,answers=[],[]
    cases = [{**row, "intent": "podium_prediction"} for row in read("prediction_cases.csv")]
    # Check every historical case before requesting paid or rate-limited generations.
    prepared = [(case, prediction_inputs(app, catalog, case)) for case in cases]
    for case, inputs in prepared:
        print(f"Evaluating {case['id']}  {case['question']}", flush=True)
        score, models = predict_case(app, catalog, case, inputs=inputs)
        scores.append(score)
        answers += models
    write("prediction_results.csv",scores)
    write("prediction_model_scores.csv",rate_rows(answers))
    if len({row["predicted_class"] for row in scores})<2:
        print("Add a case for the missing predicted class and rerun prediction.")


def qualitative(app,catalog):
    rows=[]
    for case in read("rating_cases.csv"):
        if case["intent"]=="podium_prediction":
            _,answers=predict_case(app,catalog,case)
        elif case["intent"]=="out_of_scope":
            answers=deterministic_rows(app,case,app["REFUSAL"],{},"application refusal")
        else:
            state,message=app["resolve"](case["question"],{},None,catalog,selected_intent=case["intent"])
            if message:
                raise RuntimeError(f"{case['id']} unresolved: {message}")
            evidence=query_evidence(app,case,state)
            answers=model_rows(app,case,evidence,("Zero-shot",)) if evidence["results"] else deterministic_rows(app,case,"The knowledge graph has no data for that question.",evidence,"application empty result")
        rows.extend(answers)
        for answer in answers:
            print(f'{case["id"]}  {answer["model"]}  {answer["source"]}\n{case["question"]}\n{answer["answer"]}\n')
    write("qualitative_two_raters.csv",rate_rows(rows))


def summarize():
    import pandas as pd
    rows = []
    for filename in ("qa_model_scores.csv", "prediction_model_scores.csv"):
        if not (OUT / filename).is_file():
            if filename == "prediction_model_scores.csv":
                print("Prediction scores are missing. Complete the prediction stage and run summary again.")
            continue
        frame = pd.read_csv(OUT / filename)
        for (model,style), cases in frame.loc[frame.source=="LLM"].groupby(["model","style"]):
            successful = cases[cases.error.isna()]
            row = {"model":model,"prompt_style":style,"successful_calls":len(successful),
                   "api_errors":len(cases)-len(successful)}
            for key in ("correct","faithful","explanation_fidelity","latency_seconds","input_tokens","output_tokens"):
                values = pd.to_numeric(successful[key],errors="coerce").dropna()
                row[f"{key}_mean"] = values.mean() if len(values) else ""
                row[f"{key}_scored"] = len(values)
            rows.append(row)
    write("llm_summary.csv",rows)
    if (OUT/"qa_retrieval.csv").is_file():
        frame = pd.read_csv(OUT/"qa_retrieval.csv")
        refusals = frame[frame.expected=="refuse"]
        if not refusals.empty:
            write("refusal_summary.csv",[{"correct":int((refusals.observed=="refuse").sum()),
                                          "total":len(refusals),
                                          "rate":(refusals.observed=="refuse").mean()}])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("intent","qa","prediction","ratings","summary"))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="summary":
        summarize()
        return
    app=load_app()
    catalog=app["directory"]()
    {"intent":evaluate_intents,"qa":evaluate_qa,"prediction":evaluate_prediction,"ratings":qualitative}[args.stage](app,catalog)


if __name__=="__main__":
    main()
