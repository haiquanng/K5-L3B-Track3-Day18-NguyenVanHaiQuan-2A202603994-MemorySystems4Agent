"""Repeatable offline evaluation; expected answers are used only for scoring."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import json
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as source:
        conversations = json.load(source)
    if not isinstance(conversations, list):
        raise ValueError('Conversation dataset must be a list')
    return conversations


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    normalized = unicodedata.normalize('NFC', answer).casefold()
    matches = sum(unicodedata.normalize('NFC', item).casefold() in normalized for item in expected)
    return 1.0 if matches == len(expected) else 0.5 if matches else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """0 for empty; otherwise 4*recall + 1 for concise (<=80 words).

    Measures coverage and brevity only, not semantic correctness or fluency.
    """
    if not answer.strip():
        return 0.0
    return 4 * recall_points(answer, expected) + float(len(answer.split()) <= 80)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {conversation['user_id'] for conversation in conversations}
    before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []
    for index, conversation in enumerate(conversations):
        user = conversation['user_id']
        # Index-based labels remain unique even if a dataset repeats its IDs.
        training_thread = f'train:{index}'
        threads.append(training_thread)
        for message in conversation['turns']:
            agent.reply(user, training_thread, message)
        for question_index, question in enumerate(conversation.get('recall_questions', [])):
            recall_thread = f'recall:{index}:{question_index}'
            threads.append(recall_thread)
            result = agent.reply(user, recall_thread, question['question'])
            expected = question['expected_contains']
            recalls.append(recall_points(result['response'], expected))
            qualities.append(heuristic_quality(result['response'], expected))
    growth = sum(agent.memory_file_size(user) for user in users) - before
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=sum(recalls) / len(recalls) if recalls else 0.0,
        response_quality=sum(qualities) / len(qualities) if qualities else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headings = ['Agent', 'Agent tokens only', 'Prompt tokens processed',
                'Cross-session recall', 'Response quality', 'Memory growth (bytes)', 'Compactions']
    lines = ['| ' + ' | '.join(headings) + ' |', '| ' + ' | '.join(['---'] * len(headings)) + ' |']
    for row in rows:
        cells = [row.agent_name, str(row.agent_tokens_only), str(row.prompt_tokens_processed),
                 f'{row.recall_score:.3f}', f'{row.response_quality:.3f}',
                 str(row.memory_growth_bytes), str(row.compactions)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    suites = [('Standard benchmark', 'conversations.json'),
              ('Long-Context Stress benchmark', 'advanced_long_context.json')]
    for title, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        # Never erase config.state_dir: suites only write inside their temp root.
        with TemporaryDirectory(prefix='memory-lab-') as state:
            suite_config = replace(config, state_dir=Path(state), live_mode=False)
            rows = [run_agent_benchmark(name, cls(suite_config, force_offline=True), conversations, suite_config)
                    for name, cls in [('Baseline', BaselineAgent), ('Advanced', AdvancedAgent)]]
        print(title)
        print(f"Conversations: {len(conversations)}; training turns: {sum(len(c['turns']) for c in conversations)}; "
              f"recall questions: {sum(len(c.get('recall_questions', [])) for c in conversations)}")
        print(format_rows(rows))
        print()


if __name__ == '__main__':
    main()
