"""Local checkpoint identity and integrity checks for GEMGen scoring."""
import hashlib
import json
from pathlib import Path

RELEASED = "f225dc29b08c57ce8567f6ed01b28d62146c46a16b6253ba695d972c79cc579b"
HISTORICAL = "d6b43c2c92cdf80f755003d6f06370e82607f724146eb2734ff397a0e853d898"
RECONSTRUCTION = "historical_reconstruction_step2286_seed666666_v1"
# Immutable fingerprints of the two tested exports. A renamed file is not a
# different model. A changed model must be identified explicitly.
CONFIGS = {
    RELEASED: "aee380b8a40818671c5d231e0301472079d8df793a381b4bc7885f5fc59b63fe",
    HISTORICAL: "02ded085bae4b51e2c02bcf038f6a2b30c08c14a313ef7859017b17cf5622b8f",
}
TOKENIZER = {
    "tokenizer.json": "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    "tokenizer_config.json": "c058e1ff967585f08c1c4dc1577c68a825a482b38bc0b2bff059ab113bf603bf",
    "special_tokens_map.json": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc",
}


def sha256(filename):
    h = hashlib.sha256()
    with open(filename, "rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def verify_checkpoint(args):
    model = Path(args.model_path)
    config = Path(args.dict_path) / "config.json"
    expected = getattr(args, "expected_sha256", None)
    target = getattr(args, "variant", "auto")
    digest = sha256(model)
    if expected and digest != expected.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch for {model}")
    variant = {RELEASED: "released", HISTORICAL: "historical"}.get(digest, "custom")
    if target != "auto" and target != variant:
        raise ValueError(f"Requested {target} checkpoint, found {variant}.")
    if variant == "custom" and not expected:
        raise ValueError("Unknown checkpoint. Supply --expected_sha256 from a trusted export.")
    info = {"config.json": sha256(config), model.name: digest}
    if digest in CONFIGS and info["config.json"] != CONFIGS[digest]:
        raise ValueError(f"Wrong config.json for {variant} checkpoint.")
    for name, signature in TOKENIZER.items():
        info[name] = sha256(Path(args.tokenizer_path) / name)
        if info[name] != signature:
            raise ValueError(f"Unexpected tokenizer file: {name}")
    cfg = json.loads(config.read_text())
    if (cfg.get("model_type") != "llama" or cfg.get("vocab_size") != 130239
            or cfg.get("gemgen_readout", "mol_end") != "mol_end"):
        raise ValueError("Incompatible scorer architecture, vocabulary or readout.")
    if variant == "custom" and (cfg.get("gemgen_variant") == RECONSTRUCTION
                                or info["config.json"] == CONFIGS[HISTORICAL]):
        raise ValueError("Custom weights cannot claim historical reconstruction metadata.")
    provenance = model.with_name("provenance.json")
    if variant == "historical" or provenance.is_file():
        metadata = json.loads(provenance.read_text())
        if (metadata.get("variant") == RECONSTRUCTION) != (variant == "historical"):
            raise ValueError("Checkpoint provenance mismatch.")
        for name, value in info.items():
            if metadata["sha256"].get(name) != value:
                raise ValueError(f"Provenance SHA-256 mismatch for {name}.")
    return variant, info
