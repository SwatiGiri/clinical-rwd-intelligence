import argparse
from clinical_rwd.extractor import extract_facts
from clinical_rwd.io import read_jsonl, write_extractions
from clinical_rwd.schema import NoteExtraction

def main():
    parser = argparse.ArgumentParser(prog="clinical-rwd")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("input")
    extract.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "extract":
        results = []
        for row in read_jsonl(args.input):
            note_id, text = str(row["note_id"]), str(row["text"])
            results.append(NoteExtraction(note_id=note_id, facts=extract_facts(note_id, text)))
        write_extractions(results, args.output)
        print(f"Processed {len(results)} notes; extracted {sum(len(x.facts) for x in results)} facts.")
        print(f"Wrote results to {args.output}")

if __name__ == "__main__":
    main()
