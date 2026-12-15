import json
from pathlib import Path

from clickround.grounding.converter import _mlx_backbone_path


def test_mlx_backbone_path_excludes_decoder_from_unindexed_snapshot(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    decoder_name = "custom_decoder.safetensors"
    (snapshot / "phase1_mask_decoder.json").write_text(
        json.dumps({"weights": decoder_name}), encoding="utf-8"
    )
    for name in ("model.safetensors", decoder_name, "tokenizer.json"):
        blob = blobs / name
        blob.write_text(name, encoding="utf-8")
        (snapshot / name).symlink_to(Path("../blobs") / name)

    with _mlx_backbone_path(snapshot) as backbone:
        assert {path.name for path in backbone.glob("*.safetensors")} == {"model.safetensors"}
        assert (backbone / "model.safetensors").read_text(encoding="utf-8") == "model.safetensors"
        assert (backbone / "tokenizer.json").read_text(encoding="utf-8") == "tokenizer.json"

    assert not backbone.exists()
    assert (snapshot / decoder_name).read_text(encoding="utf-8") == decoder_name
