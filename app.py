from difflib import get_close_matches
import json
import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from groq import APIError, Groq
from neo4j import GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError


def query_graph(query, **params):
    settings = st.secrets["neo4j"]
    with GraphDatabase.driver(
        settings["uri"], auth=(settings["username"], settings["password"])
    ) as driver:
        with driver.session(database=settings.get("database")) as session:
            return session.run(query, **params).data()


def normalize(value):
    plain = unicodedata.normalize("NFKD", value.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in plain if not unicodedata.combining(c))))


PODIUM_QUERY = """
MATCH (race:Race {name: $race_name, year: $year})
      <-[at:FOR_RACE]-(result:Result)-[by:BY_DRIVER]->(driver:Driver)
WHERE result.position IN [1, 2, 3]
RETURN race.raceId AS race_id, race.name AS race_name, race.year AS year,
       result.resultId AS result_id, result.position AS position,
       driver.driverId AS driver_id, driver.forename + ' ' + driver.surname AS driver,
       type(at) AS race_edge, type(by) AS driver_edge
ORDER BY position, result_id
""".strip()



# Slots listed here are the parameters passed to each read-only template.
SLOTS = {
    "constructor_podiums": ("team","year"),
    "season_driver_count": ("year",),
    "driver_season_points": ("driver", "year"),
    "teammate_head_to_head": ("first", "second", "team"),
    "race_podium": ("race", "year"),
    "circuit_races": ("circuit", "start", "end"),
    "grid_gains": ("race", "year"),
    "fastest_pit_stop": ("race", "year"),
}

QUERIES = {
    "constructor_podiums": """
MATCH (c:Constructor {constructorId:$team})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(:Race {year:$year})
RETURN c.constructor_name AS constructor, sum(CASE WHEN r.position IN [1,2,3] THEN 1 ELSE 0 END) AS podium_finishes""",
    "season_driver_count": """
MATCH (race:Race {year:$year})<-[:FOR_RACE]-(:Result)-[:BY_DRIVER]->(d:Driver)
WITH race.year AS season,count(DISTINCT d) AS drivers
RETURN season,drivers LIMIT 1""",
    "driver_season_points": """
MATCH (d:Driver {driverId:$driver})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race {year:$year})
RETURN d.forename+' '+d.surname AS driver, sum(r.points) AS gp_points,
       sum(CASE WHEN r.position=1 THEN 1 ELSE 0 END) AS wins""",
    "teammate_head_to_head": """
MATCH (a:Driver {driverId:$first})<-[:BY_DRIVER]-(x:Result)-[:FOR_RACE]->(race:Race),
      (x)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId:$team})
WITH a,race,c,min(x.positionOrder) AS a_finish
MATCH (b:Driver {driverId:$second})<-[:BY_DRIVER]-(y:Result)-[:FOR_RACE]->(race),
      (y)-[:FOR_CONSTRUCTOR]->(c)
WITH a,b,c,race,a_finish,min(y.positionOrder) AS b_finish
RETURN a.forename+' '+a.surname AS driver_a,b.forename+' '+b.surname AS driver_b,
       c.constructor_name AS team,count(*) AS shared_races,
       sum(CASE WHEN a_finish<b_finish THEN 1 ELSE 0 END) AS a_ahead,
       sum(CASE WHEN b_finish<a_finish THEN 1 ELSE 0 END) AS b_ahead,
       sum(CASE WHEN a_finish=b_finish THEN 1 ELSE 0 END) AS ties""",
    "race_podium": PODIUM_QUERY.replace("$race_name", "$race") + " LIMIT 15",
    "circuit_races": """
MATCH (c:Circuit {circuitId:$circuit})<-[:AT_CIRCUIT]-(r:Race)
WHERE $start<=r.year AND r.year<=$end
RETURN r.name AS race_name,r.year AS year,r.round AS round
ORDER BY year,round LIMIT 100""",
    "grid_gains": """
MATCH (race:Race {name:$race,year:$year})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid>0 AND r.position IS NOT NULL
WITH r,d,r.grid-r.position AS gained
ORDER BY gained DESC,d.driverId,r.resultId
WITH collect({driver:d.forename+' '+d.surname,grid:r.grid,finish:r.position,places_gained:gained}) AS results
UNWIND [row IN results WHERE row.places_gained=results[0].places_gained] AS leader
RETURN leader.driver AS driver,leader.grid AS grid,leader.finish AS finish,leader.places_gained AS places_gained
ORDER BY driver LIMIT 100""",
    "fastest_pit_stop": """
MATCH (:Race {name:$race,year:$year})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds>0
WITH p,d ORDER BY p.milliseconds,d.driverId,p.stop
WITH collect({driver:d.forename+' '+d.surname,lap:p.lap,stop:p.stop,ms:p.milliseconds}) AS stops
UNWIND [row IN stops WHERE row.ms=stops[0].ms] AS fastest
RETURN fastest.driver AS driver,fastest.lap AS lap,fastest.stop AS stop_number,fastest.ms AS milliseconds,
       fastest.ms/1000.0 AS seconds ORDER BY driver,lap LIMIT 100""",
}

SCOPE = {
    "constructor_podiums":"Grand Prix podium result entries, counting both team cars when both finish on the podium.",
    "season_driver_count":"Distinct drivers with at least one Grand Prix result entry in the season.",
    "driver_season_points":"Grand Prix results only, excluding sprints.",
    "teammate_head_to_head":"Shared GP races for this constructor across seasons. Lower positionOrder finishes ahead. Shared drives use each driver's best order per race.",
    "race_podium":"Official Grand Prix podium positions.",
    "circuit_races":"Grand Prix events held at the circuit over the inclusive period.",
    "grid_gains":"Starting grid minus official classified finish. Excludes grid zero and unclassified results. Includes tied leaders.",
    "fastest_pit_stop":"Shortest positive recorded pit-stop duration. Includes ties. The dataset records total pit-stop duration.",
}


def index_entities(drivers, teams, circuits, races):
    """Build normalized alias -> candidate IDs. Keep collisions for clarification."""
    index = {kind: {} for kind in ("driver", "team", "circuit", "race")}
    def add(kind, key, label, aliases):
        entity = {"id": key, "name": label}
        for name in aliases:
            alias = normalize(name or "")
            if not alias:
                continue
            choices = index[kind].setdefault(alias, [])
            if entity not in choices:
                choices.append(entity)
    for d in drivers:
        full = d["first"] + " " + d["last"]
        add("driver", d["id"], full, [full, d["last"]])
    for t in teams:
        names = [t["name"], t["ref"], t["name"].replace(" ", "")]
        if t["name"] == "Mercedes":
            names += ["mercedes amg"]
        add("team", t["id"], t["name"], names)
    for c in circuits:
        add("circuit", c["id"], c["name"], [c["name"], c["city"], c["ref"]])
    for r in races:
        name = r["name"]
        add("race", name, name, [name, normalize(name).removesuffix(" grand prix")])
    return index


@st.cache_data(ttl=300)
def directory():
    return index_entities(
        query_graph("MATCH (n:Driver) RETURN n.driverId AS id,n.forename AS first,n.surname AS last"),
        query_graph("MATCH (n:Constructor) RETURN n.constructorId AS id,n.constructor_name AS name,n.constructorRef AS ref"),
        query_graph("MATCH (n:Circuit) RETURN n.circuitId AS id,n.circuit_name AS name,n.circuit_loc AS city,n.circuitRef AS ref"),
        query_graph("MATCH (n:Race) RETURN DISTINCT n.name AS name"),
    )


def mentions(text, aliases):
    tokens = text.split()
    found = []
    i = 0
    while i < len(tokens):
        for end in range(min(len(tokens), i+10), i, -1):
            alias = " ".join(tokens[i:end])
            if alias in aliases:
                found.append((alias, aliases[alias]))
                i = end
                break
        else:
            i += 1
    return found


RULES = [
    ("podium_prediction", r"\bpredict\w*\b|\b(chance|probability|odds)\b.*\bpodium"),
    ("teammate_head_to_head", r"head to head|\bteammates?\b|finished ahead|beat .* more often"),
    ("fastest_pit_stop", r"(?:fastest|quickest|shortest).*pit ?stop|pit ?stop.*(?:fastest|quickest|shortest)"),
    ("grid_gains", r"(?:gain\w*|made up|climb\w*).*\b(places|positions|grid)\b|(?:places|positions).*gain"),
    ("circuit_races", r"(?:races|grands prix|events).*(?:held|hosted|staged| at )|(?:hosted|held).*races"),
    ("constructor_podiums",r"(?:how many|number of|total|count).*podium|podium (?:count|total)"),
    ("season_driver_count",r"(?:how many|number of|count|total|different).*drivers"),
    ("race_podium", r"\bpodium\b|\btop (three|3)\b|\bwho won\b|\bfirst three\b"),
    ("driver_season_points", r"\bpoints?\b|\b(?:race )?wins\b|how many .*win\b"),
]

PROMPTS = {"driver":"Which driver? Enter a full name.", "first":"Who is the first driver?",
           "second":"Who is the second driver?", "team":"Which constructor?", "race":"Which Grand Prix?",
           "circuit":"Which circuit or host city?", "year":"Which season?", "start":"Which two seasons?",
           "end":"What is the second year?"}
REFUSAL = "I don’t have the knowledge to answer that question from the supported F1 data."


def resolve(question, cache, pending, catalog):
    text = normalize(question)
    explicit = next((intent for intent, pattern in RULES if re.search(pattern, text)), None)
    previous = pending or cache
    intent = explicit or previous.get("intent")
    if intent == "podium_prediction" and not explicit:
        if not re.fullmatch(r"(?:(?:and |how about |what about |in )*(?:19|20)\d{2}|(?:and |what about |how about )?(?:the )?[a-z ]+(?:grand prix|gp))",text):
            return None,REFUSAL
    if intent == "podium_prediction":
        state = {k:previous[k] for k in ("driver","race","year") if k in previous}
        state["intent"] = intent
        for kind in ("driver","race"):
            matches = mentions(text,catalog[kind])
            if len(matches)>1:
                return None,"Please specify a single "+kind+"."
            if matches:
                options = matches[0][1]
                if len(options)>1:
                    return None,"Which "+kind+"? "+", ".join(d["name"] for d in options)
                state[kind] = options[0]
        years = re.findall(r"\b(?:19|20)\d{2}\b",text)
        if len(years)>1:
            return None,"Which single season should I use?"
        if years:
            state["year"] = int(years[0])
        return state,None
    if intent not in SLOTS or re.search(r"\b(salary|weather|fantasy|penalty points|sprint|career points)\b", text):
        return None, REFUSAL
    fields = SLOTS[intent]
    state = {key: previous[key] for key in fields if key in previous}
    state["intent"] = intent
    hits = {kind: mentions(text, aliases) for kind, aliases in catalog.items()}
    if intent == "teammate_head_to_head":
        driver_text = re.split(r"\b(?:at|for|driving for)\s+", text)[0]
        hits["driver"] = mentions(driver_text, catalog["driver"])
    if intent=="constructor_podiums" and hits["driver"] and not hits["team"]:
        return None,REFUSAL
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b",text)]
    relevant = {"driver" if k in ("first","second") else k for k in fields} & catalog.keys()
    residual = re.sub(r"\b(?:19|20)\d{2}\b"," ",text)
    for kind in relevant:
        for alias,_ in hits[kind]:
            residual = re.sub(r"\b"+re.escape(alias)+r"\b"," ",residual)
    residual = re.sub(r"\b(what about|how about|and|at|in|for|the|from|to|instead|between|with|during|season|seasons|gp|grand prix|vs|versus)\b"," ",residual).strip()
    if not explicit and residual:
        if relevant == {"driver"} and (pending or re.match(r"(how|what) about ",text)):
            similar = get_close_matches(residual, catalog["driver"], n=3, cutoff=.75)
            names = sorted({e["name"] for key in similar for e in catalog["driver"][key]})
            if names:
                return None, "Did you mean " + " or ".join(names) + "? Please give the full driver name."
            return None, f"I couldn’t find a driver matching “{residual}” in the F1 graph."
        return None, REFUSAL
    if not explicit and not years and not any(hits[k] for k in relevant):
        return None, REFUSAL
    if years:
        if "year" in fields and len(years)==1:
            state["year"] = years[0]
        elif "start" in fields and len(years)==2 and years[0]<=years[1]:
            state["start"],state["end"] = years
        elif "start" in fields and len(years)==1:
            state["start"] = state["end"] = years[0]
        elif "start" in fields and len(years)==1 and "start" not in state:
            state["start"] = years[0]
        elif "end" in fields and len(years)==1 and "end" not in state and state["start"]<years[0]:
            state["end"] = years[0]
        else:
            return None, "Please supply the year or ordered year pair supported by this question type."
    for kind in ("driver","team","race","circuit"):
        if kind not in relevant:
            continue
        items = hits[kind]
        slots = ["first","second"] if kind=="driver" and "first" in fields else [kind]
        if len(items)>len(slots):
            return None, "Please specify one value for each requested entity."
        if len(slots)==2 and len(items)==1:
            if "first" in state and "second" not in state:
                slots = ["second"]
            elif "second" in state and "first" not in state:
                slots = ["first"]
            elif "first" in state and "second" in state:
                return None, "Please name both drivers so I know which pair to compare."
        ambiguous = []
        for slot, (alias, options) in zip(slots,items):
            if len(options)>1:
                state.pop(slot,None)
                ambiguous.append("Which "+kind+" do you mean? "+", ".join(o["name"] for o in options))
            else:
                state[slot]=options[0]
        if ambiguous:
            # Process the other entity types before asking so their slots survive the reply.
            for key in relevant - {kind}:
                if key in fields and len(hits[key])==1 and len(hits[key][0][1])==1:
                    state[key]=hits[key][0][1][0]
            return state, " ".join(ambiguous)
    if "driver" in fields and not hits["driver"] and explicit:
        named = re.search(r"\bdid (.+?) (?:score|earn|get|collect|have|make|reach|win)\b",text)
        if named and named[1] not in ("he","she","they"):
            return None, f"I couldn’t find a driver matching “{named[1]}” in the F1 graph."
    for key in fields:
        if key not in state:
            return state,PROMPTS[key]
    if "first" in fields and state["first"]==state["second"]:
        state.pop("second")
        return state,"Please name a different second driver."
    return state,None


def graph_tables(rows, intent):
    nodes, edges = {}, {}
    for row in rows:
        race = f"Race:{row['race_id']}"
        result = f"Result:{row['result_id']}"
        driver = f"Driver:{row['driver_id']}"
        nodes[race] = {"id": race, "type": "Race", "label": f"{row['year']} {row['race_name']}"}
        nodes[result] = {"id": result, "type": "Result", "label": f"P{row['position']}"}
        nodes[driver] = {"id": driver, "type": "Driver", "label": row["driver"]}
        for target, kind in [(race, row["race_edge"]), (driver, row["driver_edge"])]:
            edges[(result, kind, target)] = {"source": result, "relationship": kind, "target": target}
    return list(nodes.values()), list(edges.values())


def display_trace(trace):
    st.write("Intent", trace["intent"])
    st.json(trace["entities"])
    st.code(trace["cypher"], language="cypher")
    st.write("Parameters")
    st.json(trace["parameters"])
    rows = trace["raw_results"]
    if trace["intent"] == "race_podium" and rows:
        nodes, edges = graph_tables(rows, trace["intent"])
        lines = ["digraph podium {", "rankdir=LR;", "node [shape=box];"]
        for node in nodes:
            lines.append(f'{json.dumps(node["id"])} [label={json.dumps(node["label"], ensure_ascii=False)}];')
        for edge in edges:
            lines.append(f'{json.dumps(edge["source"])} -> {json.dumps(edge["target"])} [label={json.dumps(edge["relationship"])}];')
        st.graphviz_chart("\n".join(lines + ["}"]))
        st.write("Nodes")
        st.dataframe(nodes, hide_index=True)
        st.write("Edges")
        st.dataframe(edges, hide_index=True)
        st.write("Relationship statements")
        statements = [f"({edge['source']})-[:{edge['relationship']}]->({edge['target']})" for edge in edges]
        st.code("\n".join(statements), language="text")
    st.write("Raw results")
    st.json(rows)


# Quick integration checks. These expectations come from the supplied CSVs.
# Interactive answers always execute Cypher and never read these expected values.
EXAMPLES = {
    "constructor_podiums": (
        ("How many podium finishes did Ferrari earn in 2022?", {"podium_finishes":20}),
        ("What about McLaren?", {"podium_finishes":1})),
    "season_driver_count": (
        ("How many different drivers entered Grands Prix in 2020?", {"drivers":23}),
        ("And in 2021?", {"drivers":21})),
    "driver_season_points": (
        ("How many points and wins did Lewis Hamilton have in 2021?", {"gp_points":385.5,"wins":8}),
        ("And in 2020?", {"gp_points":347.0,"wins":11})),
    "teammate_head_to_head": (
        ("Who finished ahead more often, Norris or Ricciardo at McLaren?", {"shared_races":44,"a_ahead":32,"b_ahead":12}),
        ("What about Lewis Hamilton and Valtteri Bottas at Mercedes?", {"shared_races":100,"a_ahead":75,"b_ahead":25})),
    "race_podium": (
        ("Who finished on the podium at the 2023 Monaco Grand Prix?", {"driver":["Max Verstappen","Fernando Alonso","Esteban Ocon"]}),
        ("How about 2022?", {"driver":["Sergio Pérez","Carlos Sainz","Max Verstappen"]})),
    "circuit_races": (
        ("Which races were held at Silverstone between 2019 and 2021?", {"race_name":["British Grand Prix","British Grand Prix","70th Anniversary Grand Prix","British Grand Prix"]}),
        ("What about Monza?", {"race_name":["Italian Grand Prix"]*3})),
    "grid_gains": (
        ("Who gained the most places at the 2023 British Grand Prix?", {"driver":"Sergio Pérez","places_gained":9}),
        ("What about Monaco?", {"driver":"Guanyu Zhou","places_gained":6})),
    "fastest_pit_stop": (
        ("Who had the fastest pit stop at the 2023 British Grand Prix?", {"driver":"Sergio Pérez","milliseconds":28060}),
        ("What about Monaco?", {"driver":"Pierre Gasly","milliseconds":23902})),
}


SECOND_PAIRS = {
    "driver_season_points": (
        ("How many wins and points did Norris earn in 2022?", {"gp_points":116,"wins":0}),
        ("And in 2023?", {"gp_points":184,"wins":0})),
    "constructor_podiums": (
        ("What was Ferrari’s podium count in 2023?", {"podium_finishes":9}),
        ("And McLaren?", {"podium_finishes":9})),
    "season_driver_count": (
        ("How many drivers had F1 entries in 2022?", {"drivers":22}),
        ("What about 2023?", {"drivers":22})),
    "teammate_head_to_head": (
        ("Compare teammates Max Verstappen and Sergio Pérez at Redbull.", {"shared_races":90,"a_ahead":79,"b_ahead":11}),
        ("How about Charles Leclerc and Carlos Sainz at Ferrari?", {"shared_races":89,"a_ahead":53,"b_ahead":36})),
    "race_podium": (
        ("Who made the top three at the Italian GP in 2022?", {"driver":["Max Verstappen","Charles Leclerc","George Russell"]}),
        ("And in 2023?", {"driver":["Max Verstappen","Sergio Pérez","Carlos Sainz"]})),
    "circuit_races": (
        ("Which Grands Prix were held at Silverstone from 2022 to 2023?", {"race_name":["British Grand Prix"]*2}),
        ("How about Monza?", {"race_name":["Italian Grand Prix"]*2})),
    "grid_gains": (
        ("Who gained the most positions at the Italian Grand Prix in 2022?", {"driver":["Carlos Sainz","Lewis Hamilton"],"places_gained":[14,14]}),
        ("And 2023?", {"driver":["Lance Stroll","Valtteri Bottas"],"places_gained":[4,4]})),
    "fastest_pit_stop": (
        ("Which driver recorded the quickest pit stop at the Italian GP in 2022?", {"driver":"Sergio Pérez","milliseconds":23299}),
        ("And in 2023?", {"driver":"Lando Norris","milliseconds":23727})),
}

ROUTE_EXAMPLES = {
    "podium_prediction": (
        "Predict Norris at the 2024 Miami Grand Prix", "What about 2023?",
        "Predict Charles Leclerc at the 2022 Monaco Grand Prix", "How about the British Grand Prix?"),
    "out_of_scope": (
        "What is the weather in Cairo?", "Who owns the Egyptian Premier League broadcast rights?",
        "What is Max Verstappen’s salary?", "What tyre pressures did Ferrari use yesterday?"),
}


def retrieve(state):
    intent = state["intent"]
    params = {key: state[key]["id"] if isinstance(state[key],dict) else state[key] for key in SLOTS[intent]}
    # Data from projected graph entities are serializable and reusable in the trace.
    query = QUERIES[intent].strip()
    return {"intent":intent,"entities":state,"parameters":params,"cypher":query,
            "raw_results":query_graph(query,**params)}


def answer_turn(question):
    state, message = resolve(question, st.session_state.slots, st.session_state.get("pending"), directory())
    if message:
        if state:
            st.session_state.pending = state
        return {"text":message}
    if state["intent"]=="podium_prediction":
        st.session_state.slots = state
        st.session_state.pending = None
        st.session_state.prediction_state = state
        st.session_state.open_prediction = True
        st.session_state.prediction_question = question
        return {"text":"Review the pre-race inputs in Podium prediction, then select Predict podium."}
    trace = retrieve(state)
    st.session_state.slots = state
    st.session_state.pending = None
    rows = trace["raw_results"]
    if not rows:
        return {"text":"The knowledge graph has no data for that question.","trace":trace}
    scope = SCOPE[state["intent"]]
    context = json.dumps({"question":question,"intent":state["intent"],"entities":state,
                          "scope":scope,"results":rows},ensure_ascii=False)
    fallback = pd.DataFrame(rows).to_string(index=False) + "\n" + scope
    reply = {"text":fallback,"trace":trace}
    try:
        result = Groq(api_key=st.secrets["GROQ_API_KEY"]).chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role":"system","content":"You are an F1 results analyst. Answer the question using only the retrieved evidence. Use exact names and numbers, give the relevant scope, and say if evidence is insufficient."},
                      {"role":"user","content":context}])
        reply["text"] = result.choices[0].message.content or fallback
    except (APIError, KeyError, FileNotFoundError):
        reply["error"] = "API connection error"
    return reply


def run_checks():
    results = []
    catalog = directory()
    for intent, conversation in [*EXAMPLES.items(), *SECOND_PAIRS.items()]:
        previous = {}
        for question, expected in conversation:
            try:
                state,message = resolve(question, previous, None, catalog)
                if message or state["intent"]!=intent:
                    raise ValueError(message or "Unexpected intent")
                rows = retrieve(state)["raw_results"]
                previous = state
                actual = {}
                for key,value in expected.items():
                    if isinstance(value,list):
                        actual[key] = [r[key] for r in rows]
                    elif len(rows)==1:
                        actual[key] = rows[0][key]
                passed = actual==expected
                detail = json.dumps(actual,ensure_ascii=False)
            except (KeyError, ValueError, DriverError, Neo4jError) as error:
                passed,detail = False,str(error)
            results.append({"Intent":intent,"Question":question,"Pass":passed,"Returned":detail})
    for intent, questions in ROUTE_EXAMPLES.items():
        previous = {}
        for question in questions:
            state,message = resolve(question,previous,None,catalog)
            actual = state["intent"] if state else "out_of_scope"
            passed = actual==intent and (intent!="out_of_scope" or message==REFUSAL)
            results.append({"Intent":intent,"Question":question,"Pass":passed,"Returned":message or actual})
            if state:
                previous = state
    return results


def show_graph():
    st.header("F1 chat")
    st.caption("Ask about drivers, teams, circuits, race results, qualifying or pit stops.")
    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("slots", {})
    if st.button("New conversation"):
        st.session_state.turns = []
        st.session_state.slots = {}
        st.session_state.pending = None
    with st.expander("Test all 10 intents"):
        st.caption("Runs 32 historical lookups against CSV reference answers and eight routing checks. These development checks do not call Groq or score the M1 model.")
        if st.button("Run 40 checks"):
            try:
                st.session_state.checks = run_checks()
            except (KeyError, FileNotFoundError, DriverError, Neo4jError):
                st.error("Check the Neo4j connection and project settings.")
        if "checks" in st.session_state:
            checks = st.session_state.checks
            st.write(f"{sum(item['Pass'] for item in checks)}/{len(checks)} checks passed")
            st.dataframe(checks, hide_index=True)
    question = st.chat_input("Who finished on the podium at the 2023 British Grand Prix?")
    if question:
        st.session_state.turns.append({"role": "user", "text": question})
        try:
            reply = answer_turn(question)
        except (DriverError, Neo4jError, KeyError, FileNotFoundError):
            reply = {"text": "Could not query Neo4j. Check the running instance and connection settings."}
        st.session_state.turns.append({"role": "assistant", **reply})
        if st.session_state.get("open_prediction"):
            st.rerun()
    for turn in st.session_state.turns:
        with st.chat_message(turn["role"]):
            if turn.get("error"):
                st.error(turn["error"])
            st.write(turn["text"])
            if "trace" in turn:
                with st.expander("Retrieval trace"):
                    display_trace(turn["trace"])
    with st.expander("Current entity cache"):
        st.json(st.session_state.slots)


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
    if st.session_state.get("prediction_question"):
        st.write("Chat request:", st.session_state.prediction_question)
    st.caption("Defaults are Verstappen’s pre-race inputs for 2023 round 10. Edit them to score another scenario.")
    values = {}
    actual = None
    state = st.session_state.get("prediction_state", {})
    if all(k in state for k in ("year","driver","race")):
        try:
            records = query_graph("""
                MATCH (d:Driver {driverId:$driver})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race {year:$year,name:$race})
                OPTIONAL MATCH (d)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race)
                RETURN r.grid AS grid,q.position AS quali_position,r.positionOrder AS actual
                ORDER BY r.resultId LIMIT 1""", driver=state["driver"]["id"],race=state["race"]["id"],year=state["year"])
            if records:
                record = records[0]
                actual = record["actual"]
                values = {k:record[k] for k in ("grid","quali_position") if record[k] and 1<=record[k]<=24}
        except (DriverError,Neo4jError,KeyError,FileNotFoundError):
            st.caption("Historical prefill unavailable. Enter or review the features manually.")
    if state:
        st.caption("Historical grid and qualifying are filled when available. Review all example defaults before scoring.")
    available = MODEL_FILE.is_file()
    if not available:
        st.info("To enable Predict, place the fitted M1 export in models/podium_model.joblib.")
    with st.form("prediction_inputs"):
        columns = st.columns(2)
        inputs = {}
        for i, (key, (label, default, low, high)) in enumerate(FIELDS.items()):
            inputs[key] = columns[i % 2].number_input(
                label, min_value=low, max_value=high, value=values.get(key,default),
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
    if actual is not None:
        st.write("Historical finishing order:", actual)
    elif not state and all(inputs[key] == spec[1] for key, spec in FIELDS.items()):
        st.write("Historical comparison: Verstappen finished P1 in the notebook example.")
    try:
        explain_prediction(pipeline, row, probability)
    except ImportError:
        st.info("Install shap in the project environment to see the local explanation.")


st.title("F1 Milestone 3")
if st.session_state.pop("open_prediction", False):
    st.session_state.selected_view = "Podium prediction"
view = st.radio("View", ["F1 chat", "Podium prediction"], horizontal=True, key="selected_view")
if view == "Podium prediction":
    show_prediction()
else:
    show_graph()
