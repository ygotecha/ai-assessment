# ─── agents.py ───────────────────────────────────────────────────────────────
# Five specialised agents, each with a single responsibility.
# All LLM calls go through the shared `llm()` helper → easy to swap models.

import json
import re
import ollama
from pathlib import Path
from question_2 import config


# ── shared LLM helper ─────────────────────────────────────────────────────────

def llm(prompt: str, max_tokens: int = config.MAX_TOKENS) -> str:
    """Thin wrapper around Ollama so every agent uses the same interface."""
    r = ollama.generate(
        model=config.OLLAMA_MODEL,
        prompt=prompt,
        options={"num_predict": max_tokens, "temperature": 0.2},
    )
    return r["response"].strip()


def parse_json(text: str, fallback):
    """Safely extract first JSON object/array from LLM output."""
    try:
        # grab outermost {...} or [...]
        m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        return json.loads(m.group()) if m else fallback
    except Exception:
        return fallback


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 1 — Topic Decomposer
# ─────────────────────────────────────────────────────────────────────────────

class TopicDecomposerAgent:
    """
    Reads syllabus sample and returns structured topics.
    """

    def run(self, text_sample: str) -> list[dict]:
        print("\nDecomposing syllabus into topics…")

        prompt = f"""You are a curriculum analyst. Read the syllabus below and list ALL major topics.

SYLLABUS:
{text_sample}

Respond ONLY with valid JSON — no prose, no markdown fences:
{{
  "topics": [
    {{
      "name": "Topic Name",
      "subtopics": ["sub1", "sub2"],
      "description": "one-line description"
    }}
  ]
}}"""

        raw = llm(prompt, max_tokens=1024)
        data = parse_json(raw, {})
        topics = data.get("topics", [])

        if not topics:
            return [{"name": "General Theory", "subtopics": [], "description": "Core course content"}]

        print(f"{len(topics)} topics found.")
        return topics


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 2 — Importance Evaluator
# ─────────────────────────────────────────────────────────────────────────────

class ImportanceEvaluatorAgent:
    """
    Scores each topic 1-10 using:
      • Heuristic (keyword frequency + subtopic count)
      • LLM judgement
    Final score = 40 % heuristic + 60 % LLM.
    """

    _HIGH_KW = {"safety", "fundamental", "basic", "essential", "critical",
                "weld", "electrode", "arc", "joint", "flux", "heat"}
    _LOW_KW = {"optional", "supplementary", "appendix", "glossary"}

    def run(self, topics: list[dict], text: str) -> list[dict]:
        print("\nEvaluating topic importance…")
        text_lower = text.lower()

        for t in topics:
            h = self._heuristic(t, text_lower)
            l = self._llm_score(t)
            t["importance_score"] = round(h * 0.4 + l * 0.6, 2)
            t["priority"] = (
                "High" if t["importance_score"] >= 7 else
                "Medium" if t["importance_score"] >= 4 else
                "Low"
            )

        ranked = sorted(topics, key=lambda x: x["importance_score"], reverse=True)
        print(f"Scored {len(ranked)} topics.")
        return ranked

    def _heuristic(self, t: dict, text_lower: str) -> float:
        score = 5.0
        name = t["name"].lower()
        freq = text_lower.count(name)
        score += min(freq * 0.05, 2.5)
        score += sum(1.5 for kw in self._HIGH_KW if kw in name)
        score -= sum(1.0 for kw in self._LOW_KW if kw in name)
        score += min(len(t.get("subtopics", [])) * 0.25, 1.5)

        return min(max(score, 1.0), 10.0)

    def _llm_score(t: dict) -> float:
        prompt = (
            f'Rate the exam importance of "{t["name"]}" '
            f'({t.get("description", "")}) for a trade certificate student. '
            f"Reply with ONE integer 1-10, nothing else."
        )
        try:
            raw = llm(prompt, max_tokens=5)
            return min(max(float(re.search(r"\d+", raw).group()), 1.0), 10.0)
        except Exception:
            return 5.0


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 3 — Study Planner
# ─────────────────────────────────────────────────────────────────────────────

class StudyPlannerAgent:
    def run(self, topics: list[dict]) -> list[dict]:
        print("\nBuilding 30-day study schedule…")

        study_days = config.STUDY_DAYS - config.REVISION_DAYS
        total_score = sum(t["importance_score"] for t in topics) or 1
        day_cursor = 1
        plan = []

        for t in topics:
            weight = t["importance_score"] / total_score
            allocated = max(1, round(weight * study_days))
            end_day = min(day_cursor + allocated - 1, study_days)
            allocated = end_day - day_cursor + 1

            plan.append({
                **t,
                "start_day": day_cursor,
                "end_day": end_day,
                "allocated": allocated,
                "day_range": f"Day {day_cursor}–{end_day}",
            })

            day_cursor = end_day + 1
            if day_cursor > study_days:
                break

        # Revision block
        rev_start = config.STUDY_DAYS - config.REVISION_DAYS + 1
        for i in range(config.REVISION_DAYS):
            d = rev_start + i
            plan.append({
                "name": f"Revision & Mock Test {i + 1}",
                "subtopics": ["Full syllabus review", "Timed practice test"],
                "description": "Consolidate weak areas; simulate exam conditions.",
                "importance_score": 10.0,
                "priority": "High",
                "start_day": d,
                "end_day": d,
                "allocated": 1,
                "day_range": f"Day {d}",
            })

        return plan


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 4 — Question Generator
# ─────────────────────────────────────────────────────────────────────────────

class QuestionGeneratorAgent:

    def run(self, topics: list[dict], processor) -> dict:
        print("Generating practice questions…")
        out = {}

        # Limit to important topics to stay within time budget
        targets = [t for t in topics if t["priority"] != "Low"][:10]

        for t in targets:
            context = " ".join(processor.query(t["name"]))
            out[t["name"]] = self._gen_questions(t["name"], context)
            print(f"   ✔  {t['name']}")

        return out

    def _gen_questions(topic: str, context: str) -> list[str]:
        prompt = f"""You are an exam-setter. Create 5 exam questions on "{topic}".
Mix: 2 recall, 2 application, 1 critical-thinking.

Context: {context[:1200]}

Reply ONLY with a JSON array of 5 strings:
["Q1?","Q2?","Q3?","Q4?","Q5?"]"""

        raw = llm(prompt, max_tokens=config.MAX_TOKENS)
        qs = parse_json(raw, [])

        if not isinstance(qs, list) or not qs:
            qs = [
                f"Define the key principles of {topic}.",
                f"What safety precautions are essential for {topic}?",
                f"Describe the step-by-step process involved in {topic}.",
                f"What common defects occur in {topic} and how are they prevented?",
                f"Compare two techniques used in {topic} and justify the better choice.",
            ]
        return qs[:5]


# ─────────────────────────────────────────────────────────────────────────────
# AGENT 5 — Report Generator
# ─────────────────────────────────────────────────────────────────────────────

class ReportAgent:

    def run(self, plan: list[dict], questions: dict, course_name: str) -> str:
        print("\nCompiling final report…")

        study_topics = [p for p in plan if "Revision" not in p["name"]]
        h = sum(1 for t in study_topics if t["priority"] == "High")
        m = sum(1 for t in study_topics if t["priority"] == "Medium")
        l = sum(1 for t in study_topics if t["priority"] == "Low")

        lines = [
            f"# 30-Day Study Strategy Report",
            f"**Course:** {course_name}  |  **Generated by:** Agent-Based AI Planner",
            f"**Model:** {config.OLLAMA_MODEL}  |  **Embeddings:** {config.EMBED_MODEL}",
            "",
            "---",
            "",
            "## Executive Summary",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Total Topics | {len(study_topics)} |",
            f"| High Priority | {h} |",
            f"| Medium Priority | {m} |",
            f"| Low Priority | {l} |",
            f"| Study Days | {config.STUDY_DAYS - config.REVISION_DAYS} |",
            f"| Revision Days | {config.REVISION_DAYS} |",
            "",
            "---",
            "",
            "## 🎯 Topic Priority Rankings",
            "",
            "| Rank | Topic | Priority | Score | Schedule |",
            "|------|-------|----------|-------|----------|",
        ]

        for i, t in enumerate(plan, 1):
            badge = "🔴" if t["priority"] == "High" else "🟡" if t["priority"] == "Medium" else "🟢"
            lines.append(
                f"| {i} | {t['name']} | {badge} {t['priority']} "
                f"| {t['importance_score']}/10 | {t['day_range']} |"
            )

        lines += ["", "---", "", "## 📅 Daily Study Plan", ""]

        for t in plan:
            badge = "🔴" if t["priority"] == "High" else "🟡" if t["priority"] == "Medium" else "🟢"
            lines += [
                f"### {badge} {t['name']}  `{t['day_range']}`",
                f"> {t.get('description', '')}",
                "",
            ]
            if t.get("subtopics"):
                lines.append("**Subtopics to cover:**")
                for s in t["subtopics"]:
                    lines.append(f"- {s}")
            lines.append("")

        lines += ["---", "", "Practice Questions", ""]

        for topic, qs in questions.items():
            lines.append(f"### {topic}")
            for i, q in enumerate(qs, 1):
                lines.append(f"{i}. {q}")
            lines.append("")

        lines += [
            "---",
            "",
            "## 💡 Learning Recommendations",
            "",
            "1. **Follow priority order** — High-priority topics are foundational.",
            "2. **Active recall first** — Attempt practice questions *before* re-reading notes.",
            "3. **Spaced repetition** — Briefly revisit a topic 3 days after studying it.",
            "4. **Diagram heavy topics** — For welding, draw joint types and equipment setups.",
            "5. **Safety non-negotiable** — Flag every safety rule in your notes; exams always test these.",
            "6. **Mock test on revision days** — Time yourself to simulate exam pressure.",
            "",
            "---",
            "*Powered by LLaMA 3.2 (Ollama) · MiniLM Embeddings · ChromaDB · Open-Source Stack*",
        ]

        report = "\n".join(lines)
        Path(config.REPORT_PATH).write_text(report, encoding="utf-8")
        print(f"Report saved → {config.REPORT_PATH}")
        return report
