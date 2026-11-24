"""Run the same full-interview evaluation as the replay screen, without a GUI."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from cheetsheet.conversations import ConversationStore
from cheetsheet.full_eval import run_full_evaluation
from cheetsheet.llm import LLMConfig
from cheetsheet.workspace import Workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('session_id')
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--disable-qwen-thinking', action='store_true')
    parser.add_argument('--temperature', type=float)
    args = parser.parse_args()
    try:
        ws = Workspace(args.workspace)
        conversation = ConversationStore(ws.root).load(args.session_id)
        config = LLMConfig(args.base_url, args.model, api_key=os.getenv('OPENAI_API_KEY', ''),
                           disable_qwen_thinking=args.disable_qwen_thinking, temperature=args.temperature)
        result = asyncio.run(run_full_evaluation(ws, conversation, config))
    except (ValueError, OSError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps({'evaluation_id': result.id, **result.summary()}, ensure_ascii=False, indent=2))
    return int(bool(result.summary()['failed']))


if __name__ == '__main__':
    raise SystemExit(main())
