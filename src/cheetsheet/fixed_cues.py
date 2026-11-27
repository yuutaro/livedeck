"""Registry and loader for user-editable fixed cue scripts (`<workspace>/cues/<id>.md`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .core import Source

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


FIXED_CUE_SPECS: tuple[FixedCueSpec, ...] = (
    FixedCueSpec(
        id='self_intro',
        intent='self_intro',
        label='自己紹介',
        description=(
            '面接冒頭で自己紹介を求められたとき、AI 生成を待たずに 0ms でそのまま表示する固定台本です。'
            '未作成の場合は、資料（profile / self_intro）をもとに AI がカンペカードを自動生成します。'
        ),
        template=(
            '# 自己紹介（45秒〜1分目安）\n\n'
            '〇〇大学 〇〇学部〇年の氏名と申します。\n\n'
            '大学では〇〇を専攻し、〇〇に取り組んできました。\n\n'
            '本日はどうぞよろしくお願いいたします。\n'
        ),
    ),
)

FIXED_CUE_BY_INTENT: dict[str, FixedCueSpec] = {spec.intent: spec for spec in FIXED_CUE_SPECS}


def strip_cue_markdown_heading(text: str) -> str:
    """Return spoken body text with leading markdown `#` headings stripped."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith('#')):
        lines.pop(0)
    return '\n'.join(lines).strip()


def load_fixed_cues(workspace_root: Path) -> dict[str, Source]:
    """Load existing non-empty `<workspace>/cues/<id>.md` files keyed by intent ID."""
    cues_dir = workspace_root / CUES_DIRNAME
    if not cues_dir.is_dir() or cues_dir.is_symlink():
        return {}
    loaded: dict[str, Source] = {}
    for spec in FIXED_CUE_SPECS:
        path = cues_dir / f'{spec.id}.md'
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
        loaded[spec.intent] = Source(
            id=f'C_{spec.id}',
            path=spec.rel_path,
            first_line=1,
            last_line=line_count,
            text=raw.strip(),
            document_id=f'cue:{spec.id}',
            kind=spec.intent,
            target_id='',
            headings=(spec.label,),
            title=f'固定台本：{spec.label}',
            summary=spec.description,
            mode='fixed',
        )
    return loaded
