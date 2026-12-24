"""Step 1 (reply mode): replace sender names in each chat with generic labels.

    data/raw/<Category>/<any export>.txt or .zip
 -> data/anonymized/<Category>/<Category><N>.txt

The user's own name becomes `MeuNome`; each contact becomes `<Category><N>`. The contact is
the name in WhatsApp's file name ("Conversa do WhatsApp com Ana.txt", "WhatsApp Chat with
Ana.txt") when it wrote in the chat, otherwise whoever wrote most apart from you, so renamed
files and the iPhone's `_chat.txt` work too.
Only the sender labels are replaced: names mentioned inside messages are kept.
"""

import argparse
import re
from pathlib import Path

from .. import config
from ..whatsapp import chat_name, normalize, other_author, parse_text, read_export

EXPORT_SUFFIXES = {".txt", ".zip"}


def anonymize(self_name: str, raw_dir: Path, out_dir: Path, only: set[str] | None = None) -> None:
    if not raw_dir.is_dir():
        raise SystemExit(f"Source folder '{raw_dir}' not found.")

    for category_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        category = category_dir.name
        target_dir = out_dir / category
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nCategory '{category}'")

        exports = sorted(p for p in category_dir.iterdir() if p.suffix.lower() in EXPORT_SUFFIXES)
        for index, path in enumerate(exports, start=1):
            if only is not None and path.relative_to(raw_dir).as_posix() not in only:
                continue
            label = f"{category}{index}"
            content = normalize(read_export(path))
            contact = other_author(parse_text(content), self_name, hint=chat_name(path))
            if contact is None:
                print(f"  {path.name}: no messages from anyone but you, skipped")
                continue
            content = re.sub(rf"({re.escape(contact)}):", f"{label}:", content)
            content = re.sub(rf"({re.escape(self_name)}):", f"{config.SELF_LABEL}:", content)
            (target_dir / f"{label}.txt").write_text(content, encoding="utf-8")
            print(f"  {path.name} -> {label}.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("self_name", help="your name exactly as it appears in the exports")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_CHATS_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.ANONYMIZED_CHATS_DIR)
    parser.add_argument("--only", nargs="+", metavar="CHAT",
                        help="keep only these exports, as paths inside --raw-dir (e.g. 'Amigo/WhatsApp Chat with X.txt')")
    args = parser.parse_args()
    anonymize(args.self_name, args.raw_dir, args.out_dir, set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
