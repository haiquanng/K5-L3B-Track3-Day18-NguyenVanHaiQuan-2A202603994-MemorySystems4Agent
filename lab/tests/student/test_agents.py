from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager, UserProfileStore, estimate_tokens,
    extract_profile_updates, summarize_messages,
)
import benchmark


def make_config(tmp_path: Path):
    """Use an isolated offline configuration with a small compact trigger."""
    return replace(load_config(tmp_path), state_dir=tmp_path / 'state',
                   live_mode=False, compact_threshold_tokens=100,
                   compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / 'profiles')
    assert store.read_text('alice') == ''
    assert store.file_size('alice') == 0
    path = store.write_text('alice', 'Trà sen; trà sen')
    store.write_text('bob', 'Trà đào')
    assert path.name == 'User.md' and path.is_relative_to(tmp_path / 'profiles')
    assert store.edit_text('alice', 'Trà sen', 'Cacao') is True
    assert store.read_text('alice') == 'Cacao; trà sen'
    assert store.edit_text('alice', 'absent', 'x') is False
    assert store.edit_text('alice', '', 'x') is False
    assert UserProfileStore(store.root_dir).read_text('alice') == 'Cacao; trà sen'
    assert store.file_size('alice') == len('Cacao; trà sen'.encode('utf-8'))
    assert store.read_text('bob') == 'Trà đào'


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(100, 2)
    original = [{'role': 'user', 'content': 'Mình tên là Bảo Trân.'}]
    original += [{'role': 'user', 'content': 'Chi tiết hệ thống lặp lại. ' * 30 + str(i)}
                 for i in range(20)]
    for msg in original:
        manager.append('long', **msg)
    ctx = manager.context('long')
    assert ctx['messages'] == original[-2:]
    assert 'Bảo Trân' in ctx['summary']
    assert manager.compaction_count('long') > 1
    assert estimate_tokens(ctx['summary']) < sum(estimate_tokens(m['content']) for m in original[:-2])
    assert manager.compaction_count('unseen') == 0
    assert manager.context('unseen')['messages'] == []
    # Callers must not be able to erase memory through a returned context.
    ctx['messages'].clear()
    assert manager.context('long')['messages'] == original[-2:]


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline, advanced = BaselineAgent(config, True), AdvancedAgent(config, True)
    text = 'Mình tên là Bảo Trân. Mình đang sống ở Hà Tĩnh.'
    baseline.reply('a', 'learn', text)
    advanced.reply('a', 'learn', text)
    restarted = AdvancedAgent(config, True)
    question = 'Tên mình và nơi mình đang sống là gì?'
    assert 'Bảo Trân' in baseline.reply('a', 'learn', question)['response']
    assert 'Bảo Trân' not in baseline.reply('a', 'fresh', question)['response']
    answer = restarted.reply('a', 'fresh', question)['response']
    assert 'Bảo Trân' in answer and 'Hà Tĩnh' in answer
    assert 'Bảo Trân' not in restarted.reply('b', 'other', question)['response']


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline, advanced = BaselineAgent(config, True), AdvancedAgent(config, True)
    for index in range(30):
        message = 'Thông tin kỹ thuật về hàng đợi và xử lý sự kiện. ' * 20 + str(index)
        baseline.reply('a', 'long', message)
        advanced.reply('a', 'long', message)
    assert advanced.compaction_count('long') > 0
    assert 0 < advanced.prompt_token_usage('long') < baseline.prompt_token_usage('long')
    assert advanced.token_usage('long') == baseline.token_usage('long')


@pytest.mark.parametrize('user_id', ['', '.', '..', '../escape', 'x/y', 'x\\y', 'C:drive', '/tmp/out'])
def test_unsafe_profile_ids_are_rejected(tmp_path, user_id):
    with pytest.raises(ValueError):
        UserProfileStore(tmp_path).write_text(user_id, 'private')


def test_profile_symlink_cannot_escape_root(tmp_path):
    root, outside = tmp_path / 'profiles', tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    UserProfileStore(root).path_for('alice').parent.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        UserProfileStore(root).write_text('alice', 'private')
    assert not (outside / 'User.md').exists()


@pytest.mark.parametrize('message', [
    'Mình có sống ở Hà Tĩnh không', 'Mình tên là An phải không?',
    'Nếu mình chuyển sang sống ở Tokyo thì sao?',
    'Mình không sống ở Hà Nội.', 'Giả sử mình làm bác sĩ.',
    'Mình sẽ chuyển sang sống ở Tokyo năm sau.',
    'Mình đi họp ở Hà Nội.', 'Bạn tên là Mai.',
])
def test_questions_negations_and_hypotheses_do_not_become_facts(message):
    assert extract_profile_updates(message) == {}


def test_extraction_correction_and_nfd():
    text = 'Mình tên là Khánh Vy. Mình không còn ở Huế, giờ mình sống ở Hà Tĩnh.'
    facts = extract_profile_updates(unicodedata.normalize('NFD', text))
    assert facts['name'] == 'Khánh Vy'
    assert facts['location'] == 'Hà Tĩnh'
    assert extract_profile_updates('Mình không còn làm bác sĩ, giờ chuyển sang kỹ sư dữ liệu.')['profession'] == 'kỹ sư dữ liệu'


def test_profile_preferences_and_noise_survive_restart(tmp_path):
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, True)
    for message in (
        'Mình tên là Khánh Vy. Mình ở Cần Thơ và làm kỹ sư dữ liệu.',
        'Đồ uống yêu thích là trà sen. Món ăn yêu thích là bún cá.',
        'Mình nuôi một bé mèo tên Mít. Mình quan tâm đến Rust và robotics.',
        'Mình muốn bạn trả lời ngắn gọn theo 3 bullet có ví dụ.',
        'Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Hà Tĩnh.',
        'Hà Nội chỉ là nơi đi họp, mình không sống ở đó.',
        'Bác sĩ chỉ là câu đùa, nghề của mình vẫn là kỹ sư dữ liệu.',
        'Mình có sống ở Cần Thơ không?',
    ):
        agent.reply('vy', 'learn', message)
    agent = AdvancedAgent(config, True)
    answer = agent.reply('vy', 'new', 'Tóm tắt thông tin của mình: tên, nơi ở, nghề, đồ uống, món ăn, thú cưng, mối quan tâm và style trả lời.')['response']
    for value in ('Khánh Vy', 'Hà Tĩnh', 'kỹ sư dữ liệu', 'trà sen', 'bún cá', 'mèo', 'Mít', 'Rust', 'robotics', '3 bullet'):
        assert value in answer
    for stale in ('Cần Thơ', 'Hà Nội', 'Bác sĩ'):
        assert stale not in answer


@pytest.mark.parametrize('agent_class', [BaselineAgent, AdvancedAgent])
def test_same_thread_label_does_not_leak_between_users(tmp_path, agent_class):
    agent = agent_class(make_config(tmp_path), True)
    agent.reply('alice', 'shared', 'Mình tên là Ánh Mai.')
    assert 'Ánh Mai' not in agent.reply('bob', 'shared', 'Mình tên gì?')['response']
    assert 'Ánh Mai' in agent.reply('alice', 'shared', 'Mình tên gì?')['response']


def test_exact_prompt_and_conversation_accounting(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), True)
    agent.profile_store.write_text('a', 'abcdefgh')  # two estimated tokens
    first = agent.reply('a', 't', 'abcd')  # one token, no duplicate current message
    assert first['prompt_tokens'] == 3
    assert agent.prompt_token_usage('t') == 3
    assert agent.token_usage('t') == 1 + estimate_tokens(first['response'])
    second = agent.reply('a', 't', 'efgh')
    expected_second_prompt = 2 + 1 + estimate_tokens(first['response']) + 1
    assert second['prompt_tokens'] == expected_second_prompt
    assert agent.prompt_token_usage('t') == 3 + expected_second_prompt


def test_summary_correction_does_not_restore_stale_fact():
    manager = CompactMemoryManager(20, 1)
    manager.append('t', 'user', 'Mình ở Cần Thơ. ' + 'Chi tiết. ' * 20)
    manager.append('t', 'user', 'Mình không còn ở Cần Thơ, giờ mình sống ở Hà Tĩnh.')
    for _ in range(5):
        manager.append('t', 'user', 'Bối cảnh cần nén. ' * 30)
    summary = manager.context('t')['summary']
    assert 'Hà Tĩnh' in summary
    assert 'Cần Thơ' not in summary


def test_summary_does_not_learn_assistant_claims():
    summary = summarize_messages([
        {'role': 'user', 'content': 'Mình tên là Ánh Mai.'},
        {'role': 'assistant', 'content': 'Mình tên là người khác.'},
    ])
    assert 'Ánh Mai' in summary and 'người khác' not in summary


@pytest.mark.parametrize('threshold,keep', [(0, 2), (20, 0), (-1, 1)])
def test_invalid_compact_settings_fail_early(threshold, keep):
    with pytest.raises(ValueError):
        CompactMemoryManager(threshold, keep)


def test_benchmark_counts_all_users_and_handles_empty(tmp_path):
    config = make_config(tmp_path)
    assert benchmark.run_agent_benchmark('empty', AdvancedAgent(config, True), [], config) == benchmark.BenchmarkRow('empty', 0, 0, 0, 0, 0, 0)
    conversations = [
        {'id': 'duplicate', 'user_id': user, 'turns': [f'Mình tên là {name}.'],
         'recall_questions': [{'question': 'Mình tên gì?', 'expected_contains': [name]}]}
        for user, name in [('a', 'Minh'), ('b', 'Lan')]
    ]
    advanced = AdvancedAgent(config, True)
    row = benchmark.run_agent_benchmark('Advanced', advanced, conversations, config)
    assert row.recall_score == 1
    assert row.memory_growth_bytes == sum(advanced.memory_file_size(user) for user in ('a', 'b'))
    assert row.prompt_tokens_processed > 0 and row.agent_tokens_only > 0


def test_benchmark_main_repeatable_and_preserves_runtime(tmp_path, monkeypatch, capsys):
    config = replace(make_config(tmp_path), data_dir=Path(__file__).resolve().parents[2] / 'raw-data')
    store = UserProfileStore(config.state_dir / 'profiles')
    store.write_text('existing', 'keep this file')
    monkeypatch.setattr(benchmark, 'load_config', lambda *args: config)
    benchmark.main()
    first = capsys.readouterr().out
    benchmark.main()
    assert capsys.readouterr().out == first
    assert 'Standard' in first and 'Stress' in first
    assert store.read_text('existing') == 'keep this file'
    assert list(config.state_dir.rglob('User.md')) == [store.path_for('existing')]


@pytest.mark.parametrize('message', [
    'Nhắc lại giúp mình tên và style trả lời mình thích.',
    'Nhắc lại tên, món ăn yêu thích và mình nuôi con gì.',
    'Sang phiên mới rồi, nhắc lại giúp mình tên và nghề nghiệp.',
    'Mình đang làm việc ở thư viện.',
    'Mình làm việc từ xa với nhóm cũ.',
])
def test_recall_requests_and_work_activity_do_not_overwrite_profile(message):
    assert extract_profile_updates(message) == {}


def test_affirmative_correction_before_negative_old_value():
    facts = extract_profile_updates('Giờ mình đang ở Hà Tĩnh chứ không còn ở Cần Thơ nữa.')
    assert facts['location'] == 'Hà Tĩnh'
    assert extract_profile_updates('Mình làm kỹ sư dữ liệu chứ không còn là bác sĩ nữa.')['profession'] == 'kỹ sư dữ liệu'


def test_interests_keep_the_full_list():
    facts = extract_profile_updates('Mình thích Rust, robotics và xử lý tín hiệu.')
    assert facts['interests'] == 'Rust, robotics và xử lý tín hiệu'


def test_explicit_current_profession_without_pronoun():
    facts = extract_profile_updates('Nghề nghiệp hiện tại vẫn là kỹ sư dữ liệu.')
    assert facts['profession'] == 'kỹ sư dữ liệu'


def test_case_distinct_users_have_distinct_persistent_profiles(tmp_path):
    store = UserProfileStore(tmp_path / 'profiles')
    store.write_text('Alice', 'alpha')
    store.write_text('alice', 'beta')
    assert store.read_text('Alice') == 'alpha'
    assert store.read_text('alice') == 'beta'


@pytest.mark.parametrize('noise', [
    'Mình chuyển sang sống ở Hà Tĩnh.',
    'Mình ở Hà Nội để họp.',
    'Bạn mình tên là An.',
    'Mẹ tôi sống ở Tokyo.',
])
def test_home_moves_visits_and_other_people_do_not_corrupt_profile(tmp_path, noise):
    agent = AdvancedAgent(make_config(tmp_path), True)
    agent.reply('a', 'learn', 'Mình tên là Mai. Mình sống ở Huế. Mình làm kỹ sư dữ liệu.')
    agent.reply('a', 'learn', noise)
    answer = AdvancedAgent(make_config(tmp_path), True).reply(
        'a', 'fresh', 'Nhắc lại tên, nơi ở và nghề nghiệp hiện tại của mình.')['response']
    assert 'Tên: Mai;' in answer
    assert 'Nghề nghiệp hiện tại: kỹ sư dữ liệu' in answer
    assert ('Hà Tĩnh' if 'chuyển sang' in noise else 'Huế') in answer
    assert 'Hà Nội' not in answer and 'Tokyo' not in answer


@pytest.mark.parametrize('message', ['Mình tên gì', 'Mình làm nghề gì', 'Mình sống ở Tokyo đúng không'])
def test_unpunctuated_questions_are_not_facts(message):
    assert extract_profile_updates(message) == {}


def test_summary_notes_do_not_grow_on_repeated_compaction():
    summary = summarize_messages([{'role': 'user', 'content': 'Mã dự án là ORION.'}])
    assert summarize_messages([{'role': 'summary', 'content': summary}]) == summary
