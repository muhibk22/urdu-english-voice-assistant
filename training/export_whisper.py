import argparse
from common.paths import project_path


def main():
    parser = argparse.ArgumentParser(description="Export selected Transformers Whisper to CTranslate2")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--quantization", choices=("float32", "float16", "int8"), default="float32")
    args = parser.parse_args()
    from ctranslate2.converters import TransformersConverter
    source, destination = project_path(args.model), project_path(args.output)
    if destination.exists():
        parser.error("Export directory already exists")
    if not (source/"tokenizer.json").exists():
        from transformers import WhisperTokenizerFast
        WhisperTokenizerFast.from_pretrained(str(source)).save_pretrained(str(source))
    converter = TransformersConverter(str(source), copy_files=["tokenizer.json", "preprocessor_config.json"])
    converter.convert(str(destination), quantization=args.quantization)
    print(destination)


if __name__ == "__main__":
    main()
