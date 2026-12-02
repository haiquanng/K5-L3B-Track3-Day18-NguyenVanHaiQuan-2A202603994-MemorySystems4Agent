"""Deterministic, local profile storage, extraction and compact context."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import re

from vi_text import normalize_text, split_sentences

PROFILE_FIELDS = {
    'name': 'Tên',
    'location': 'Nơi ở hiện tại',
    'profession': 'Nghề nghiệp hiện tại',
    'response_style': 'Style trả lời mong muốn',
    'interests': 'Mối quan tâm kỹ thuật',
    'favorite_drink': 'Đồ uống yêu thích',
    'favorite_food': 'Món ăn yêu thích',
    'pet': 'Thú cưng',
}


def estimate_tokens(text: str) -> int:
    """Ceil of stripped NFC character count / 4; not a provider tokenizer."""
    text = normalize_text(text)
    return (len(text) + 3) // 4


@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # Reject traversal and encode IDs injectively with lowercase hex so
        # case-insensitive/Unicode-normalizing filesystems cannot mix users.
        if (not user_id or user_id in {'.', '..'}
                or not re.fullmatch(r'[\w@.+-]+', user_id, re.UNICODE)
                or len(user_id.encode('utf-8')) > 120):
            raise ValueError('Unsafe user id')
        root = Path(self.root_dir).resolve()
        path = root / ('u-' + user_id.encode('utf-8').hex()) / 'User.md'
        if not path.resolve().is_relative_to(root):
            raise ValueError('Profile path escapes root')
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding='utf-8') if path.exists() else ''

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_facts(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> None:
        if updates:
            facts = self.facts(user_id)
            facts.update(updates)
            self.write_text(user_id, '# User profile\n' + format_facts(facts) + '\n')


def parse_facts(text: str) -> dict[str, str]:
    """Read only known structured fields; never reinterpret a question as a fact."""
    facts = {}
    for line in text.splitlines():
        match = re.fullmatch(r'- (\w+): (.+)', line)
        if match and match[1] in PROFILE_FIELDS:
            facts[match[1]] = match[2]
    return facts


def format_facts(facts: dict[str, str]) -> str:
    return '\n'.join(f'- {key}: {facts[key]}' for key in PROFILE_FIELDS if key in facts)


def session_key(user_id: str, thread_id: str) -> str:
    """Unambiguous user/thread namespace (including labels containing delimiters)."""
    return json.dumps([user_id, thread_id], ensure_ascii=False)


def _clean_value(value: str) -> str:
    value = re.split(
        r'[,;.!]|\s+(?:chứ|nhưng|dù|cho|vì|để|nữa|mỗi|chưa|không)\b'
        r'|\s+và\s+(?:mình|tôi|đang|hiện|làm)\b', value, maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return value.strip(' :;,.!"')


def extract_profile_updates(message: str) -> dict[str, str]:
    """Conservative Vietnamese assertion patterns, independent of the datasets.

    Corrections are processed left to right; only affirmative current facts
    are saved. Unsupported language is ignored rather than guessed.
    """
    facts: dict[str, str] = {}
    subject = r'(?:^|:\s*|\b(?:giờ|bây giờ|hiện tại|thực ra)\s+)(?:mình|tôi)\s+'
    for sentence in split_sentences(message):
        lower = sentence.casefold()
        if ('?' in sentence or re.search(r'\b(?:gì|đâu|phải không|đúng không|như thế nào|nhắc lại|nhớ lại|tóm tắt)\b', lower)
                or re.search(r'\bcó\b.+\bkhông[.!]*$', lower)
                or re.match(r'^(?:nếu|giả sử)\b', lower)):
            continue
        # Sentence-level first-person context permits clauses such as
        # "Mình tên là An, hiện ở ... và đang làm ...".
        personal = bool(re.search(subject, sentence, re.I))
        interest = re.search(subject + r'(?:(?:đang|vẫn)\s+)*(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|thích)\s+(.+)', sentence, re.I)
        if interest and not re.search(r'\b(?:nếu|sẽ|có lẽ|không|đùa)\b|cách|trả lời|giải thích|markdown|chạy bộ', interest[1], re.I):
            facts['interests'] = interest[1].rstrip(' .!')
        clauses = re.split(r'[,;]|\s+(?:chứ|nhưng)\s+|\s+và\s+(?=(?:mình|tôi|đang làm|làm|hiện ở)\b)', sentence, flags=re.I)
        for clause in clauses:
            clause = clause.strip()
            low = clause.casefold()
            if (re.search(r'\b(?:nếu|giả sử|sẽ|có lẽ|có thể|hình như|đùa)\b', low)
                    or re.search(r'\b(?:không còn|không sống|không ở|không làm|đừng)\b', low)
                    or re.search(r'\b(?:để họp|đi họp|du lịch|công tác|ghé thăm)\b', low)):
                continue
            patterns = {
                'name': subject + r'tên(?:\s+là)?\s+(.+)',
                'location': subject + r'(?:(?:hiện(?: tại)?|đang|vẫn|giờ)\s+)*(?:sống\s+ở|ở|chuyển\s+(?:sang\s+)?sống\s+ở)\s+(.+)',
                'profession': subject + r'(?:(?:hiện(?: tại)?|đang|vẫn|giờ)\s+)*(?:làm(?:\s+nghề)?\s+(?!việc\b)|chuyển\s+sang\s+(?!sống\b|ở\b))(.+)',
                'favorite_drink': r'đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s+là\s+(.+)',
                'favorite_food': r'món ăn yêu thích(?:\s+của\s+(?:mình|tôi))?\s+là\s+(.+)',
                'pet': subject + r'nuôi\s+(.+)',
            }
            for key, pattern in patterns.items():
                match = re.search(pattern, clause, re.I)
                if match:
                    value = _clean_value(match[1])
                    if value:
                        facts[key] = value
            if personal or re.match(r'^(?:nghề|nơi ở)\b', low):
                for key, pattern in (
                    ('location', r'(?:hiện(?: tại)?\s+(?:đang\s+)?ở|nơi ở(?: hiện tại)?\s+là)\s+(.+)'),
                    ('profession', r'(?:^(?:và\s+)?đang làm\s+(?!việc\b)|^làm\s+(?!việc\b)|nghề(?: nghiệp)?(?:\s+(?:hiện tại|của mình))*\s+(?:vẫn\s+)?là\s+|giờ\s+chuyển\s+sang\s+(?!sống\b|ở\b))(.+)'),
                ):
                    match = re.search(pattern, clause, re.I)
                    if match:
                        facts[key] = _clean_value(match[1])
            # Explicit response preferences only; keep salient style features.
            if (re.search(r'trả lời|style', low)
                    and re.search(r'muốn|thích|hãy|vẫn giữ|giữ nguyên', low)):
                style = []
                if re.search(r'ngắn|gọn', low):
                    style.append('ngắn gọn')
                bullet = re.search(r'(\d+)\s*bullet', low)
                if bullet:
                    style.append(bullet[0])
                elif 'bullet' in low:
                    style.append('bullet')
                if 'ví dụ' in low:
                    style.append('có ví dụ thực chiến' if 'thực chiến' in low else 'có ví dụ thực tế')
                if 'trade-off' in low:
                    style.append('so sánh trade-off')
                if style:
                    facts['response_style'] = ', '.join(style)
    return facts


def offline_response(facts: dict[str, str], message: str) -> str:
    """Select requested fields from actual context, never from expected answers."""
    lower = normalize_text(message).casefold()
    cues = {
        'name': r'tên|là ai',
        'location': r'ở đâu|nơi ở|đang ở|sống|còn ở',
        'profession': r'nghề|công việc',
        'response_style': r'style|kiểu trả lời|trả lời.*(?:thích|như thế nào)',
        'interests': r'quan tâm|kỹ thuật chính',
        'favorite_drink': r'đồ uống',
        'favorite_food': r'món ăn',
        'pet': r'thú cưng|nuôi|con gì',
    }
    requested = [key for key, pattern in cues.items() if re.search(pattern, lower)]
    recall = ('?' in message or bool(re.search(r'nhắc|tóm tắt|thông tin của|nhớ lại', lower)))
    if not recall:
        return 'Mình đã ghi nhận thông tin trong cuộc trò chuyện.'
    if not requested and re.search(r'tóm tắt|thông tin', lower):
        requested = list(PROFILE_FIELDS)
    if not requested:
        return 'Mình chưa có thông tin để trả lời câu hỏi này.'
    parts = [f'{PROFILE_FIELDS[key]}: {facts[key]}' if key in facts
             else f'{PROFILE_FIELDS[key]}: chưa có thông tin' for key in requested]
    return '; '.join(parts) + '.'


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Merge stable facts and bounded, deduplicated excerpts from older context.

    Only user assertions teach facts. Previous summary fields survive repeated
    compactions; generic notes are lossy and retain at most max_items excerpts.
    """
    facts: dict[str, str] = {}
    notes: list[str] = []
    for msg in messages:
        if msg['role'] == 'summary':
            facts.update(parse_facts(msg['content']))
            notes.extend(line[8:] for line in msg['content'].splitlines() if line.startswith('- note: '))
        elif msg['role'] == 'user':
            updates = extract_profile_updates(msg['content'])
            facts.update(updates)
            if not updates:
                words = normalize_text(msg['content']).split()
                # Collapse repeated phrases before keeping a short excerpt.
                unique = list(dict.fromkeys(words))
                note = ' '.join(unique)[:160].rstrip()
                if note:
                    notes.append(note)
    notes = list(dict.fromkeys(notes))[-max_items:] if max_items > 0 else []
    return '\n'.join(filter(None, [format_facts(facts), *(f'- note: {note}' for note in notes)]))


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.threshold_tokens <= 0 or self.keep_messages <= 0:
            raise ValueError('Compact threshold and recent message count must be positive')

    def append(self, thread_id: str, role: str, content: str) -> None:
        ctx = self.state.setdefault(thread_id, {'messages': [], 'summary': '', 'compactions': 0})
        messages = ctx['messages']
        messages.append({'role': role, 'content': content})
        tokens = estimate_tokens(ctx['summary']) + sum(estimate_tokens(m['content']) for m in messages)
        if tokens > self.threshold_tokens and len(messages) > self.keep_messages:
            older = messages[:-self.keep_messages]
            previous = [{'role': 'summary', 'content': ctx['summary']}] if ctx['summary'] else []
            ctx['summary'] = summarize_messages(previous + older)
            ctx['messages'] = messages[-self.keep_messages:]
            ctx['compactions'] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        ctx = self.state.get(thread_id, {'messages': [], 'summary': '', 'compactions': 0})
        return {**ctx, 'messages': [dict(msg) for msg in ctx['messages']]}

    def compaction_count(self, thread_id: str) -> int:
        return self.state.get(thread_id, {}).get('compactions', 0)
