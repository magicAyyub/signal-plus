from pathlib import Path


def rectify_directory(directory: Path, key_words: list[str]) -> None:
    """
    Change in each label file containing corresponding keyword they associated label number.
    label file example: 0 0.17538875598086123 0.27910685805422647 0.2180023923444976 0.46570972886762363
    """
    if not directory.is_dir():
        raise ValueError(f"The provided path {directory} is not a valid directory.")

    mapping = enumerate(key_words)
    label_map = {key_word: str(index) for index, key_word in mapping}

    for file_path in directory.iterdir():
        if file_path.is_file() and any(
            key_word in file_path.name for key_word in key_words
        ):
            with open(file_path, "r") as f:
                content = f.read().strip()
                parts = content.split()

            parts[0] = label_map[
                next(
                    key_word
                    for key_word in key_words
                    if key_word in file_path.name
                )
            ]
            with open(file_path, "w") as f:
                f.write(" ".join(parts) + "\n") 



if __name__ == "__main__":
    keywords = ["hello", "iloveyou", "thankyou", "eat", "help", "no", "yes"]
    
    for split in ["train", "test"]:
        print(f"\n{'='*50}")
        print(f"Processing {split} labels...")
        print('='*50)
        dir_to_clean = Path(f"data/{split}/labels/")
        rectify_directory(dir_to_clean, keywords)
