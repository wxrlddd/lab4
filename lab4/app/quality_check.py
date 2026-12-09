import argparse
import os
import sys

from flashcards import AppError, make_cards, parse_args


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Відповіді моделі на 10 контрольних конспектів.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--model")
    own = parser.parse_args()
    args = parse_args(["--model", own.model] if own.model else [])
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "quality_prompts.txt"), encoding="utf-8") as file:
        prompts = [line.strip() for line in file if line.strip()]
    out_dir = os.path.join(here, "..", "demo")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"quality_{own.label}.md")
    total = 0.0
    with open(path, "w", encoding="utf-8") as out:
        out.write(f"# Якість відповідей: {own.label}, модель {args.model}\n\n")
        for number, prompt in enumerate(prompts, 1):
            out.write(f"## {number}. {prompt}\n\n")
            try:
                result = make_cards(prompt, 3, args, show_progress=False)
                total += result["seconds"]
                for card in result["cards"]:
                    out.write(f"- **{card['q']}** — {card['a']}\n")
                out.write(f"\n_{result['seconds']:.1f} с, спроб: {result['attempts']}_\n\n")
            except AppError as error:
                out.write(f"Помилка: {error}\n\n")
            print(f"{number}/{len(prompts)}", flush=True)
        out.write(f"Сумарний час: {total:.1f} с\n")
    print(f"Збережено у {path}")


if __name__ == "__main__":
    main()
