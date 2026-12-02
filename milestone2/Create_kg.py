import os
import csv
from datetime import date
from neo4j import GraphDatabase

folder = os.path.dirname(os.path.abspath(__file__))

# ---------- 1. Read config.txt by key ----------
config = {}
with open(os.path.join(folder, "config.txt"), encoding="utf-8-sig") as f:
    for line in f:
        if "=" in line:
            key, value = line.strip().split("=", 1)
            config[key.strip()] = value.strip()

# ---------- 2. Helpers to clean values ----------
def missing(v):
    return v is None or v.strip() == "" or v.strip() == "\\N"   # \N or empty = missing

def to_int(v):
    return None if missing(v) else int(v)

def to_float(v):
    return None if missing(v) else float(v)

def to_str(v):
    return None if missing(v) else v

def to_date(v):
    return None if missing(v) else date.fromisoformat(v)

def read_csv(name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))

def clean(props):
    return {k: v for k, v in props.items() if v is not None}   # drop missing properties

# ---------- 3. Entity nodes ----------
def load_drivers(session):
    rows = []
    for r in read_csv("drivers.csv"):
        rows.append(clean({
            "driverId": to_int(r["driverId"]),
            "driverRef": to_str(r["driverRef"]),
            "number": to_int(r["number"]),
            "code": to_str(r["code"]),
            "forename": to_str(r["forename"]),
            "surname": to_str(r["surname"]),
            "dob": to_date(r["dob"]),
            "nationality": to_str(r["nationality"]),
        }))
    session.run("""
        UNWIND $rows AS row
        MERGE (d:Driver {driverId: row.driverId})
        SET d += row
    """, rows=rows)
    print("Drivers loaded:", len(rows))

def load_constructors(session):
    rows = []
    for r in read_csv("constructors.csv"):
        rows.append(clean({
            "constructorId": to_int(r["constructorId"]),
            "constructorRef": to_str(r["constructorRef"]),
            "constructor_name": to_str(r["name"]),               # CSV "name" -> schema "constructor_name"
            "constructor_nationality": to_str(r["nationality"]),
        }))
    session.run("""
        UNWIND $rows AS row
        MERGE (c:Constructor {constructorId: row.constructorId})
        SET c += row
    """, rows=rows)
    print("Constructors loaded:", len(rows))

def load_circuits(session):
    rows = []
    for r in read_csv("circuits.csv"):
        rows.append(clean({
            "circuitId": to_int(r["circuitId"]),
            "circuitRef": to_str(r["circuitRef"]),
            "circuit_name": to_str(r["name"]),
            "circuit_loc": to_str(r["location"]),
            "circuit_country": to_str(r["country"]),
            "lat": to_float(r["lat"]),
            "lng": to_float(r["lng"]),
            "alt": to_int(r["alt"]),
        }))
    session.run("""
        UNWIND $rows AS row
        MERGE (c:Circuit {circuitId: row.circuitId})
        SET c += row
    """, rows=rows)
    print("Circuits loaded:", len(rows))

def load_seasons(session):
    rows = [{"year": to_int(r["year"])} for r in read_csv("seasons.csv")]   # Season only has year
    session.run("""
        UNWIND $rows AS row
        MERGE (s:Season {year: row.year})
    """, rows=rows)
    print("Seasons loaded:", len(rows))

def load_status(session):
    rows = []
    for r in read_csv("status.csv"):
        rows.append(clean({
            "statusId": to_int(r["statusId"]),
            "status": to_str(r["status"]),
        }))
    session.run("""
        UNWIND $rows AS row
        MERGE (s:Status {statusId: row.statusId})
        SET s += row
    """, rows=rows)
    print("Status loaded:", len(rows))

def load_races(session):
    rows = []
    for r in read_csv("races.csv"):
        rows.append({
            "props": clean({
                "raceId": to_int(r["raceId"]),
                "year": to_int(r["year"]),
                "round": to_int(r["round"]),
                "name": to_str(r["name"]),
                "date": to_date(r["date"]),
                "time": to_str(r["time"]),
            }),
            "circuitId": to_int(r["circuitId"]),   # used only for the relationship, not stored
        })
    session.run("""
        UNWIND $rows AS row
        MERGE (ra:Race {raceId: row.props.raceId})
        SET ra += row.props
        WITH ra, row
        MATCH (c:Circuit {circuitId: row.circuitId})
        MATCH (s:Season {year: row.props.year})
        MERGE (ra)-[:AT_CIRCUIT]->(c)
        MERGE (ra)-[:IN_SEASON]->(s)
    """, rows=rows)
    print("Races loaded:", len(rows))

# ---------- 4. Fact nodes ----------
def run_in_batches(session, query, rows, batch_size=2000):
    # send big tables in chunks of 2000 rows so Neo4j handles them quickly
    for i in range(0, len(rows), batch_size):
        session.run(query, rows=rows[i:i + batch_size])

def load_results(session):
    rows = []
    for r in read_csv("results.csv"):
        rows.append({
            "props": clean({
                "resultId": to_int(r["resultId"]),
                "number": to_int(r["number"]),
                "grid": to_int(r["grid"]),
                "position": to_int(r["position"]),
                "positionText": to_str(r["positionText"]),
                "positionOrder": to_int(r["positionOrder"]),
                "points": to_float(r["points"]),
                "laps": to_int(r["laps"]),
                "time": to_str(r["time"]),
                "milliseconds": to_int(r["milliseconds"]),
                "fastestLap": to_int(r["fastestLap"]),
                "rank": to_int(r["rank"]),
                "fastestLapTime": to_str(r["fastestLapTime"]),
                "fastestLapSpeed": to_float(r["fastestLapSpeed"]),
            }),
            "raceId": to_int(r["raceId"]),               # these 4 IDs are only used for relationships
            "driverId": to_int(r["driverId"]),
            "constructorId": to_int(r["constructorId"]),
            "statusId": to_int(r["statusId"]),
        })
    run_in_batches(session, """
        UNWIND $rows AS row
        MERGE (res:Result {resultId: row.props.resultId})
        SET res += row.props
        WITH res, row
        MATCH (ra:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MATCH (c:Constructor {constructorId: row.constructorId})
        MATCH (s:Status {statusId: row.statusId})
        MERGE (res)-[:FOR_RACE]->(ra)
        MERGE (res)-[:BY_DRIVER]->(d)
        MERGE (res)-[:FOR_CONSTRUCTOR]->(c)
        MERGE (res)-[:HAS_STATUS]->(s)
    """, rows)
    print("Results loaded:", len(rows))

def load_qualifying(session):
    rows = []
    for r in read_csv("qualifying.csv"):
        rows.append({
            "props": clean({
                "qualifyId": to_int(r["qualifyId"]),
                "number": to_int(r["number"]),
                "position": to_int(r["position"]),
                "q1": to_str(r["q1"]),
                "q2": to_str(r["q2"]),     # empty q2/q3 are dropped by clean()
                "q3": to_str(r["q3"]),
            }),
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "constructorId": to_int(r["constructorId"]),
        })
    run_in_batches(session, """
        UNWIND $rows AS row
        MERGE (q:Qualifying {qualifyId: row.props.qualifyId})
        SET q += row.props
        WITH q, row
        MATCH (ra:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MATCH (c:Constructor {constructorId: row.constructorId})
        MERGE (q)-[:FOR_RACE]->(ra)
        MERGE (q)-[:BY_DRIVER]->(d)
        MERGE (q)-[:FOR_CONSTRUCTOR]->(c)
    """, rows)
    print("Qualifying loaded:", len(rows))

def load_pit_stops(session):
    rows = []
    for r in read_csv("pit_stops.csv"):
        race_id, driver_id, stop = to_int(r["raceId"]), to_int(r["driverId"]), to_int(r["stop"])
        rows.append({
            "props": clean({
                "eventId": f"{race_id}:{driver_id}:{stop}",   # built ID, a string like "841:153:1"
                "stop": stop,
                "lap": to_int(r["lap"]),
                "time": to_str(r["time"]),
                "duration": to_str(r["duration"]),
                "milliseconds": to_int(r["milliseconds"]),
            }),
            "raceId": race_id,
            "driverId": driver_id,
        })
    run_in_batches(session, """
        UNWIND $rows AS row
        MERGE (p:PitStop {eventId: row.props.eventId})
        SET p += row.props
        WITH p, row
        MATCH (ra:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MERGE (p)-[:FOR_RACE]->(ra)
        MERGE (p)-[:BY_DRIVER]->(d)
    """, rows)
    print("PitStops loaded:", len(rows))

# ---------- 5. Main ----------
driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
with driver.session(database=config.get("DATABASE")) as session:
    constraints = [("Driver", "driverId"), ("Constructor", "constructorId"), ("Circuit", "circuitId"),
                   ("Season", "year"), ("Status", "statusId"), ("Race", "raceId"),
                   ("Result", "resultId"), ("Qualifying", "qualifyId"), ("PitStop", "eventId")]
    for label, key in constraints:
        session.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE")

    load_drivers(session)
    load_constructors(session)
    load_circuits(session)
    load_seasons(session)
    load_status(session)
    load_races(session)

    load_results(session)
    load_qualifying(session)
    load_pit_stops(session)

    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print("Total:", nodes, "nodes,", rels, "relationships")
driver.close()