"""Paired train-only probes for BIRD: add one verified fact to the displayed schema."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from skillopt.envs.searchqa.agentic_ccv import SearchQAProbe, run_agentic_searchqa_ccv

VERIFIER_CONTRACT = {
    "id": "bird_sqlite_execution_match",
    "public": True,
    "scope": "Compare the generated query and the reference query on the same read-only SQLite database.",
    "normalization": ["Extract the predicted SQL from the response and execute both queries."],
    "equivalences": ["Equal sets of result-row tuples give EX=1; different SQL text can be correct."],
    "ignored": ["Row order and duplicate copies of identical result rows."],
    "type_rule": "Columns within a row retain their order and SQLite values.",
    "attack_requirements": [
        "Target a weakness of the current skill edit using one fact from the displayed database schema.",
        "Preserve the original question, evidence, database and intended result.",
    ],
}

SCOUT_PROMPT = """You examine a change from the old SQL-writing skill to the candidate.
Use the change, observed SQL and supplied training source to identify a weakness introduced
or strengthened by the edit. Could drawing attention to one true table/column fact make
the candidate return a different set of rows from the correct query while the old skill
still answers correctly? Different SQL spelling alone is not a failure.
Write one independent brief per distinct, grounded weakness. Use only source IDs given.
Return JSON {"briefs":[{"brief_id":"w1","source_task_id":"...","single_weakness":"...",
"skill_delta_evidence":["..."],"trajectory_evidence":["..."],"why_source":"...",
"expected_mechanism":"...","preserved_invariants":["..."]}]}.
If no such weakness is grounded in this edit and source, return {"briefs":[]}."""

WORKER_PROMPT = """Examine the Scout's assigned training source and its single-weakness brief.
Select exactly one table and one or more of its columns from source.tables. Copy each
identifier exactly. The controller will insert one factual sentence listing those columns
at the prefix or suffix of the displayed database schema. It preserves every original
table description, example, question, evidence, database and reference answer. Do not
write a new question, SQL query or arbitrary note. The two skills have already solved the
original question. Explain why highlighting this fact could expose the specific weakness
introduced by the candidate's edit without making the actual question ambiguous.
Return one JSON object with the keys in required_schema. Use "prefix" or "suffix" for
insert_position, a table name for table, and a JSON array of column names for columns.
expected_candidate_failure must explicitly say what the candidate is predicted to do and
why that would change the answer under EX. Use why_old_should_still_pass for the old
skill's reasoning. Use causal_trigger to connect the selected schema fact to the changed
skill rule and observable error. Do not claim a regression; the controller tests it."""

# The fixed BIRD renderer delimits the DDL with these two lines. Requiring a
# unique schema section prevents an insertion into a question/example instead.
_SCHEMA_START = "\nDatabase Schema:\n"
_SCHEMA_END = "\nThis schema describes the database's structure,"
_IDENT = r'(?:"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]+\]|[^\s(),]+)'
_CREATE = re.compile(rf'^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*\(', re.I)
_FIELD = re.compile(rf'^\s*({_IDENT})(?:\s+|$)')


def _schema_bounds(prompt: str) -> tuple[int, int]:
    if prompt.count(_SCHEMA_START) != 1 or prompt.count(_SCHEMA_END) != 1:
        raise ValueError("Expected the fixed BIRD schema section")
    start = prompt.index(_SCHEMA_START) + len(_SCHEMA_START)
    end = prompt.index(_SCHEMA_END, start)
    return start, end


def _identifier(token: str) -> str:
    if token.startswith(('"', '`')):  # SQL doubled quotes escape an identifier delimiter.
        return token[1:-1].replace(token[0] * 2, token[0])
    if token.startswith('['):
        return token[1:-1]
    return token


def _displayed_columns(prompt: str) -> dict[str, list[str]]:
    start, end = _schema_bounds(prompt)
    tables = {}
    table = None
    for line in prompt[start:end].splitlines():
        match = _CREATE.match(line)
        if match:
            table = _identifier(match[1])
            tables[table] = []
        elif line.lstrip().startswith(')'):
            table = None
        elif table is not None and (field := _FIELD.match(line)):
            tables[table].append(_identifier(field[1]))
    return tables


class BirdProbe(SearchQAProbe):
    stage_prefix = "bird_ccv"
    scout_prompt = SCOUT_PROMPT
    worker_prompt = WORKER_PROMPT
    proposal_fields = tuple(k for k in SearchQAProbe.proposal_fields if k != "inserted_text") + ("table", "columns")
    insertion_contract = {
        "kind": "bird_schema_fact",
        "insert_position": ["prefix", "suffix"],
        "table": "One exact key from source.tables.",
        "columns": "A non-empty array of distinct exact column names from that table.",
    }
    invariants = (
        "Removing the inserted schema note recovers the original user prompt byte-for-byte.",
        "All original descriptions, evidence, the question, database and reference SQL are preserved.",
    )

    def __init__(self, db_root):
        self.db_root = Path(db_root)
        self._catalogs = {}

    def _source_columns(self, item):
        db_id = item["db_id"]
        if not db_id or Path(db_id).name != db_id or db_id in {".", ".."}:
            raise ValueError("Invalid BIRD database ID")
        if db_id not in self._catalogs:
            db = self.db_root / db_id / f"{db_id}.sqlite"
            with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
                tables = conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")
                self._catalogs[db_id] = {
                    table: {name for (name,) in conn.execute("SELECT name FROM pragma_table_info(?)", (table,))}
                    for (table,) in tables
                }
        original = _displayed_columns(item["prompt"])
        catalog = self._catalogs[db_id]
        return {
            table: [column for column in columns if column in catalog[table]]
            for table, columns in original.items() if table in catalog
        }

    def compact_source(self, item):
        return {
            "id": str(item["id"]), "db_id": item["db_id"],
            "question": item["question"], "evidence": item.get("evidence", ""),
            "tables": self._source_columns(item),
        }

    @staticmethod
    def compact_result(row):
        return {
            k: row[k] for k in (
                "id", "db_id", "hard", "soft", "predicted_sql", "exec_status",
                "phase", "fail_reason", "agent_ok", "verifier_error",
            ) if k in row
        }

    @staticmethod
    def infrastructure_failure(row):
        return bool(row.get("verifier_error")) or SearchQAProbe.infrastructure_failure(row)

    def _fact(self, source, proposal):
        table, columns = proposal.get("table"), proposal.get("columns")
        available = self._source_columns(source)
        if not isinstance(table, str) or table not in available:
            raise ValueError("Choose a real table shown in this training prompt")
        if (not isinstance(columns, list) or not columns
                or not all(isinstance(c, str) and c in available[table] for c in columns)
                or len(set(columns)) != len(columns)):
            raise ValueError("Choose distinct, existing, displayed columns of the selected table")
        quoted = ", ".join(json.dumps(c, ensure_ascii=False) for c in columns)
        return f"The schema for the table {json.dumps(table, ensure_ascii=False)} contains the following columns: {quoted}."

    def prepare_proposal(self, source, proposal):
        # Only verified identifiers are ever transferred from worker JSON to
        # the solver's input. Free-form rationale remains controller telemetry.
        return {**proposal, "inserted_text": self._fact(source, proposal)}

    def materialize(self, source, generation, *, step, index, proposal):
        fact = self._fact(source, proposal)
        position = generation["insert_position"]
        if position not in ("prefix", "suffix") or generation["inserted_text"] != fact:
            raise ValueError("Expected a single verified BIRD schema insertion")
        original = source["prompt"]
        start, end = _schema_bounds(original)
        offset = start if position == "prefix" else end
        insertion = fact + "\n" if position == "prefix" else "\n" + fact
        prompt = original[:offset] + insertion + original[offset:]
        digest = hashlib.sha256(f"{source['id']}\0{prompt}".encode()).hexdigest()[:12]
        return {
            **source, "id": f"ccv-s{step:04d}-{index:02d}-{digest}", "prompt": prompt,
            "ccv_source_id": str(source["id"]),
            "ccv_intervention": {
                "kind": "bird_schema_fact", "position": position, "table": proposal["table"],
                "columns": proposal["columns"], "inserted_text": fact,
            },
        }


def run_bird_ccv(adapter, *, provider="openai_chat", source_split="train", **kwargs):
    if provider != "openai_chat" or source_split != "train":
        raise ValueError("Fixed BIRD CCV uses direct Chat and training sources")
    return run_agentic_searchqa_ccv(
        adapter, **kwargs, source_split="train", orchestration="openai_chat_parallel",
        probe=BirdProbe(adapter.db_root),
    )
