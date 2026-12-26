"""Write api/openapi.json and api/collection.json. Every example is computed by score.py."""

import json
from pathlib import Path

from api.score import NOTICE, REQUIRED, load, rank, score

HERE = Path(__file__).parent
M, PLANS = load(HERE / "logistic.json"), load(HERE / "example-plans.json")
R = load(HERE.parent / "docs/results-2024.json")
T, RULE = R["results"]["logistic regression"], R["results"]["last-year rule"]

MODEL = {"name": "late-again", "type": "logistic regression", "predicts": "A new late deposit reported for the following year",
         "testYear": 2024, "plansTested": R["test_plans"],
         "newlyLateInRiskiest1Percent": {"model": round(T["precision@1%"], 3), "simpleRule": round(RULE["precision@1%"], 3),
                                         "random": round(T["base_rate"], 3)},
         "newlyLateInRiskiest5Percent": {"model": round(T["precision@5%"], 3), "simpleRule": round(RULE["precision@5%"], 3)},
         "status": "API design with a mock server. Not a live service.", "notice": NOTICE}
ONE = score(PLANS[0], M) | {"notice": NOTICE}
BATCH = {"plans": [PLANS[2], PLANS[0], PLANS[1]]}
RANKED = {"count": 3, "ranking": rank(BATCH["plans"], M), "notice": NOTICE}
BAD = {k: v for k, v in PLANS[0].items() if k != "employeeContributions"}
ERROR = {"error": "missing_field", "field": "employeeContributions",
         "message": "employeeContributions is required. Use the amount participants contributed for the year."}

ABOUT = ("Rank small 401(k) plans by how likely they are to report a new late deposit next year, from numbers on Form 5500-SF.\n\n"
         "This is an API design with a mock server, not a live service. The mock always returns the saved examples. They were "
         "computed with the published logistic model for three invented plans.\n\n" + NOTICE + "\n\n"
         "Built by Robert Torres, Arc Intelligence. Not legal, tax or investment advice.")


def spec():
    num = lambda d, ex: {"type": "number", "minimum": 0, "description": d, "example": ex}
    a = PLANS[0]
    plan = {"type": "object", "required": REQUIRED, "properties": {
        "planRef": {"type": "string", "description": "Your own reference. Do not send names or EINs.", "example": "PLAN-A"},
        "participants": {"type": "integer", "minimum": 0, "description": "Participants with account balances", "example": a["participants"]},
        "assetsStart": num("Net assets at the start of the year", a["assetsStart"]),
        "assetsEnd": num("Net assets at the end of the year", a["assetsEnd"]),
        "employeeContributions": num("Participant contributions for the year", a["employeeContributions"]),
        "employerContributions": num("Employer contributions for the year", a["employerContributions"]),
        "adminExpenses": num("Administrative expenses paid from the plan", a["adminExpenses"]),
        "otherExpenses": num("Other expenses paid from the plan", 0),
        "lateDepositAmount": num("Line 10a amount. Use 0 if none was reported.", a["lateDepositAmount"]),
        "lateYearBefore": {"type": "boolean", "nullable": True, "description": "Whether the prior year's filing reported late deposits. Leave out if unknown.", "example": True},
        "fidelityBond": num("Fidelity bond amount. Use 0 if there is none.", a["fidelityBond"]),
        "correctiveDistributions": num("Corrective or deemed distributions", 0),
        "defaultInvestment": {"type": "boolean", "default": False, "description": "Plan feature code 2T"},
        "autoEnrollment": {"type": "boolean", "default": False, "description": "Plan feature code 2S"},
        "industryCode": {"type": "string", "description": "Six-digit business code from the filing", "example": a["industryCode"]},
        "state": {"type": "string", "description": "Two-letter state", "example": a["state"]}}}
    ref = lambda n: {"$ref": f"#/components/schemas/{n}"}
    js = lambda s, ex: {"content": {"application/json": {"schema": s, "example": ex}}}
    invalid = {"description": "A required field is missing"} | js(ref("Error"), ERROR)
    unauth = {"description": "Missing or invalid token"}
    score_schema = {"type": "number", "minimum": 0, "maximum": 1, "description": "Use it to order plans. It is not a reliable probability."}
    return {"openapi": "3.0.3",
            "info": {"title": "Late Again Plan Ranking API", "version": "1.0.0", "description": ABOUT,
                     "contact": {"name": "Robert Torres", "url": "https://arcintelligence.net/"},
                     "license": {"name": "MIT", "url": "https://opensource.org/licenses/MIT"}},
            "externalDocs": {"description": "Code, tests and results", "url": "https://github.com/RTorres1980/late-again"},
            "servers": [{"url": "https://{mockId}.mock.pstmn.io", "description": "Postman mock server", "variables": {"mockId": {"default": "your-mock-id"}}}],
            "security": [{"bearerAuth": []}],
            "tags": [{"name": "Model", "description": "What the model is and how well it did"}, {"name": "Plans", "description": "Rank or explain plans"}],
            "paths": {
                "/model": {"get": {"tags": ["Model"], "summary": "Get the model and its test results", "operationId": "getModel",
                                   "responses": {"200": {"description": "Model facts"} | js(ref("Model"), MODEL), "401": unauth}}},
                "/rankings": {"post": {"tags": ["Plans"], "summary": "Rank a list of plans", "operationId": "rankPlans",
                                       "requestBody": {"required": True} | js({"type": "object", "required": ["plans"], "properties": {"plans": {"type": "array", "minItems": 1, "maxItems": 1000, "items": ref("Plan")}}}, BATCH),
                                       "responses": {"200": {"description": "Plans in order, the first to look at first"} | js(ref("Ranking"), RANKED), "401": unauth, "422": invalid}}},
                "/explanations": {"post": {"tags": ["Plans"], "summary": "Explain one plan's score", "operationId": "explainPlan",
                                           "requestBody": {"required": True} | js(ref("Plan"), PLANS[0]),
                                           "responses": {"200": {"description": "The score and what drove it"} | js(ref("Explanation"), ONE), "401": unauth, "422": invalid}}}},
            "components": {"securitySchemes": {"bearerAuth": {"type": "http", "scheme": "bearer"}}, "schemas": {
                "Plan": plan, "Model": {"type": "object", "properties": {k: {"type": {str: "string", int: "integer", dict: "object"}[type(v)]} for k, v in MODEL.items()}},
                "Ranking": {"type": "object", "properties": {"count": {"type": "integer"}, "ranking": {"type": "array", "items": {"type": "object", "properties": {
                    "rank": {"type": "integer"}, "planRef": {"type": "string"}, "score": score_schema,
                    "simpleRuleFlag": {"type": "boolean", "description": "What the rule 'late this year' alone would say"}, "mainReason": {"type": "string"}}}}, "notice": {"type": "string"}}},
                "Explanation": {"type": "object", "properties": {"planRef": {"type": "string"}, "score": score_schema, "simpleRuleFlag": {"type": "boolean"},
                    "explanation": {"type": "object", "description": "baseline + reasons + allOtherFactors is the log-odds behind the score", "properties": {
                        "baseline": {"type": "number"}, "reasons": {"type": "array", "items": {"type": "object", "properties": {"factor": {"type": "string"}, "effect": {"type": "number"}}}}, "allOtherFactors": {"type": "number"}}}, "notice": {"type": "string"}}},
                "Error": {"type": "object", "properties": {"error": {"type": "string"}, "field": {"type": "string"}, "message": {"type": "string"}}}}}}


def request(name, method, path, desc, tests, code, reply, body=None, status="OK"):
    req = {"method": method, "header": [{"key": "Content-Type", "value": "application/json"}] if body else [],
           "url": {"raw": "{{baseUrl}}" + path, "host": ["{{baseUrl}}"], "path": [path[1:]]}, "description": desc}
    if code != 200:
        req["header"].append({"key": "x-mock-response-code", "value": str(code)})
    if body:
        req["body"] = {"mode": "raw", "raw": json.dumps(body, indent=1), "options": {"raw": {"language": "json"}}}
    return {"name": name, "event": [{"listen": "test", "script": {"type": "text/javascript", "exec": tests}}], "request": req,
            "response": [{"name": name, "originalRequest": {k: v for k, v in req.items() if k != "description"}, "status": status, "code": code,
                          "_postman_previewlanguage": "json", "header": [{"key": "Content-Type", "value": "application/json"}], "body": json.dumps(reply, indent=1)}]}


def collection():
    j = "const j = pm.response.json();"
    ok = "pm.test('200 OK', () => pm.response.to.have.status(200));"
    return {"info": {"name": "Late Again Plan Ranking API", "description": ABOUT, "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"},
            "auth": {"type": "bearer", "bearer": [{"key": "token", "value": "{{apiKey}}", "type": "string"}]},
            "item": [
                request("Get the model", "GET", "/model", "What the model predicts and how it did on its one test year, beside the simple rule and random picks.",
                        [j, ok, "pm.test('Model beats the simple rule in the riskiest 1%', () => pm.expect(j.newlyLateInRiskiest1Percent.model).to.be.above(j.newlyLateInRiskiest1Percent.simpleRule));"], 200, MODEL),
                request("Rank three plans", "POST", "/rankings", "Send plans in any order and get them back with the first to look at first.",
                        [j, ok, "pm.test('Every plan is ranked, highest score first', () => {",
                         "  pm.expect(j.ranking.map(p => p.rank)).to.eql([1, 2, 3]);",
                         "  pm.expect(j.ranking.map(p => p.score)).to.eql(j.ranking.map(p => p.score).sort((a, b) => b - a));", "});"], 200, RANKED, BATCH),
                request("Explain one plan", "POST", "/explanations", "The three facts that moved a plan's score most. Positive effects raise it.",
                        [j, ok, "pm.test('The parts add up to the score', () => {",
                         "  const e = j.explanation, z = e.baseline + e.allOtherFactors + e.reasons.reduce((t, r) => t + r.effect, 0);",
                         "  pm.expect(1 / (1 + Math.exp(-z))).to.be.closeTo(j.score, 0.0002);", "});"], 200, ONE, PLANS[0]),
                request("Leave out a required field (422)", "POST", "/explanations", "Shows the error for a missing field.",
                        [j, "pm.test('422 and names the field', () => {", "  pm.response.to.have.status(422);", "  pm.expect(j.field).to.eql('employeeContributions');", "});"],
                        422, ERROR, BAD, "Unprocessable Entity")]}


if __name__ == "__main__":
    (HERE / "openapi.json").write_text(json.dumps(spec(), indent=1) + "\n")
    (HERE / "collection.json").write_text(json.dumps(collection(), indent=1) + "\n")
