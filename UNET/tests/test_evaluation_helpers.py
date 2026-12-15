from scripts._evaluation import CLASSES, folder_counts

def test_class_list_has_ten_unique_labels():
    assert len(CLASSES) == 10
    assert len(set(CLASSES)) == 10

def test_empty_folder_counts(tmp_path):
    assert folder_counts(tmp_path) == {name: 0 for name in CLASSES}

def test_counts_supported_extensions_only(tmp_path):
    (tmp_path / "cat").mkdir()
    (tmp_path / "cat" / "sample.png").write_bytes(b"placeholder")
    (tmp_path / "cat" / "notes.txt").write_text("not an image")
    assert folder_counts(tmp_path)["cat"] == 1
