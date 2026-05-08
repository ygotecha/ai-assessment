# Agent pipeline:
#   PDF Processor  →  Topic Decomposer  →  Importance Evaluator
#   →  Study Planner  →  Question Generator  →  Report Generator

import time
from pathlib import Path

from question_2.pdf_processor import PDFProcessor
from question_2.agents import (
    TopicDecomposerAgent,
    ImportanceEvaluatorAgent,
    StudyPlannerAgent,
    QuestionGeneratorAgent,
    ReportAgent,
)

from question_2 import config


def main():
    t0 = time.time()
    print("=" * 60)
    print("Study Planner")
    print("=" * 60)

    if not Path(config.PDF_PATH).exists():
        raise FileNotFoundError(
            f"PDF not found: {config.PDF_PATH}\n"
        )

    processor = PDFProcessor().load()

    text_sample = processor.sampled_text(max_chars=12_000)

    topics = TopicDecomposerAgent().run(text_sample)
    topics = ImportanceEvaluatorAgent().run(topics, text_sample)
    plan = StudyPlannerAgent().run(topics)
    questions = QuestionGeneratorAgent().run(topics, processor)
    course_name = Path(config.PDF_PATH).stem.replace("_", " ").title()
    report = ReportAgent().run(plan, questions, course_name)
    print(f"  Report - {config.REPORT_PATH}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
