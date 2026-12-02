"""Registry and loader for user-editable fixed cue scripts (`<workspace>/cues/<id>.md`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .core import Source
from .i18n import load_cue_seed, tr
from .taxonomy import DEFAULT_TAG_REGISTRY, NON_ACTIONABLE_TAG_IDS, TagRegistry

CUES_DIRNAME = 'cues'


@dataclass(frozen=True, slots=True)
class FixedCueSpec:
    id: str
    intent: str
    label: str
    description: str
    template: str

    @property
    def rel_path(self) -> str:
        return f'{CUES_DIRNAME}/{self.id}.md'


_BUILTIN_TEMPLATES: dict[str, tuple[str, str]] = {
    'self_intro': (
        (
            '面接冒頭で自己紹介を求められたとき、AI 生成を待たずに 0ms でそのまま表示する固定台本です。'
            '未作成の場合は、資料（profile / self_intro）をもとに AI が回答骨子カードを自動生成します。'
        ),
        (
            '# 自己紹介（45秒〜1分目安）\n\n'
            '〇〇大学 〇〇学部〇年の氏名と申します。\n\n'
            '大学では〇〇を専攻し、〇〇に取り組んできました。\n\n'
            '本日はどうぞよろしくお願いいたします。\n'
        ),
    ),
    'opening': (
        '面接冒頭の挨拶・接続確認に対して 0ms でそのまま表示する固定台本です。',
        '# オープニング\n\nよろしくお願いいたします。\n',
    ),
    'closing': (
        '面接終了時の挨拶に対して 0ms でそのまま表示する固定台本です。',
        '# クロージング\n\n本日は貴重なお時間をいただきありがとうございました。引き続きよろしくお願いいたします。\n',
    ),
}

DEFAULT_SEEDED_CUE_IDS: tuple[str, ...] = ('opening', 'closing')


def seed_default_cues(workspace_root: Path, *, lang: str | None = None) -> None:
    """Ensure default greeting cue markdown files (`cues/opening.md`, `cues/closing.md`) exist."""
    cues_dir = workspace_root / CUES_DIRNAME
    cues_dir.mkdir(parents=True, exist_ok=True)
    for cue_id in DEFAULT_SEEDED_CUE_IDS:
        path = cues_dir / f'{cue_id}.md'
        if not path.exists():
            tmpl = load_cue_seed(cue_id, lang=lang) or _BUILTIN_TEMPLATES[cue_id][1]
            path.write_text(tmpl, encoding='utf-8')


def fixed_cue_spec_for(tag, *, lang: str | None = None) -> FixedCueSpec:
    """Build a FixedCueSpec for any IntentTagSpec (including opening/closing or newly switched tags)."""
    if tag.id in _BUILTIN_TEMPLATES:
        desc = tr(f'cues.{tag.id}.description', lang=lang)
        tmpl = load_cue_seed(tag.id, lang=lang) or _BUILTIN_TEMPLATES[tag.id][1]
    else:
        desc = tr('cues.generic.description', lang=lang, label=tag.label)
        tmpl = tr('cues.generic.template', lang=lang, label=tag.label)
    return FixedCueSpec(
        id=tag.id,
        intent=tag.id,
        label=tag.label,
        description=desc,
        template=tmpl,
    )


def fixed_cue_specs_for(tags: TagRegistry = DEFAULT_TAG_REGISTRY) -> tuple[FixedCueSpec, ...]:
    """Build FixedCueSpec entries for all tags whose response_mode is `fixed_script`."""
    specs: list[FixedCueSpec] = []
    for tag in tags:
        if tag.response_mode != 'fixed_script' or tag.id in NON_ACTIONABLE_TAG_IDS:
            continue
        specs.append(fixed_cue_spec_for(tag))
    return tuple(specs)


FIXED_CUE_SPECS: tuple[FixedCueSpec, ...] = fixed_cue_specs_for(DEFAULT_TAG_REGISTRY)
FIXED_CUE_BY_INTENT: dict[str, FixedCueSpec] = {spec.intent: spec for spec in FIXED_CUE_SPECS}


def strip_cue_markdown_heading(text: str) -> str:
    """Return spoken body text with leading markdown `#` headings stripped."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith('#')):
        lines.pop(0)
    return '\n'.join(lines).strip()


def load_fixed_cues(workspace_root: Path, tags: TagRegistry = DEFAULT_TAG_REGISTRY) -> dict[str, Source]:
    """Load existing non-empty `<workspace>/cues/<id>.md` files keyed by tag ID."""
    cues_dir = workspace_root / CUES_DIRNAME
    if not cues_dir.is_dir() or cues_dir.is_symlink():
        return {}
    loaded: dict[str, Source] = {}
    for tag in tags:
        if tag.response_mode != 'fixed_script':
            continue
        path = cues_dir / f'{tag.id}.md'
        if not path.is_file() or path.is_symlink():
            continue
        try:
            raw = path.read_text(encoding='utf-8-sig')
        except OSError:
            continue
        body = strip_cue_markdown_heading(raw)
        if not body:
            continue
        line_count = max(1, len(raw.splitlines()))
        desc = _BUILTIN_TEMPLATES[tag.id][0] if tag.id in _BUILTIN_TEMPLATES else f'「{tag.label}」の固定台本です。'
        loaded[tag.id] = Source(
            id=f'C_{tag.id}',
            path=f'{CUES_DIRNAME}/{tag.id}.md',
            first_line=1,
            last_line=line_count,
            text=raw.strip(),
            document_id=f'cue:{tag.id}',
            kind=tag.id,
            target_id='',
            headings=(tag.label,),
            title=f'固定台本：{tag.label}',
            summary=desc,
            mode='fixed',
        )
    return loaded
