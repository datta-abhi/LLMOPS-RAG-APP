from pathlib import Path
import re

TIMESTAMP_PATTERN = re.compile(r'\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}\.\d{3}')

def clean_transcript_text(transcript: str)->str:
    """ Remove timestamp lines from transcript and return only spoken text part"""
    lines = transcript.splitlines()
    cleaned_lines = []

    for  line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if TIMESTAMP_PATTERN.match(stripped):
            continue
        cleaned_lines.append(stripped)

    return "\n".join(cleaned_lines)

def load_and_clean_transcripts(original_dir: Path | str, new_dir: Path | str):
    """ Typehinting says dir can be either a Path object or a str """

    ## create path from string or Path object
    ORIGINAL_PATH = Path(original_dir)
    NEW_PATH = Path(new_dir)

    # create new dir if not exists
    NEW_PATH.mkdir(parents=True, exist_ok=True)

    # get path of all txt files in transcripts folder
    transcripts = ORIGINAL_PATH.glob("*txt")
    for transcript_path in transcripts:
        # read txt file using Path object
        file_content = transcript_path.read_text(encoding="utf-8")

        # clean the text
        cleaned_content = clean_transcript_text(file_content)

        # extract the filename
        filename = transcript_path.name

        # create output path
        OUTPUT_PATH = NEW_PATH/filename

        # write cleaned file content to cleaned folder
        OUTPUT_PATH.write_text(data = cleaned_content, encoding='utf-8')


if __name__=="__main__":
    load_and_clean_transcripts(original_dir = Path("./transcripts"),
                               new_dir = Path("./cleaned_transcripts"))
