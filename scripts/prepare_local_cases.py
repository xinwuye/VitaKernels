"""Build a fresh host-only evaluation set; do not distribute the authors' seeds."""

import argparse
import os
from pathlib import Path
import secrets
import tempfile

import yaml

from vitakernels.inputs.builder import build_suite_case_pack
from vitakernels.evaluation.io import canonical_digest, load_case_pack, load_protocol, write_case_pack
from vitakernels.inputs.planning import assert_case_packs_disjoint, validate_case_pack
from vitakernels.evaluation.schema import CasePackManifest, EvaluationSetName
from vitakernels.evaluation.suite import discover_suite_contracts, get_suite_definition
from publish_case_packs import _commitment


def prepare(suite):
    destination = suite.case_pack_manifest_path.parent
    dev_path = destination / "development.yaml"
    final_path = destination / "final_evaluation.yaml"
    if final_path.exists() or suite.case_pack_manifest_path.exists():
        raise FileExistsError("Refusing to overwrite existing cases. Use verify or a fresh checkout.")
    protocol = load_protocol(suite.protocol_path)
    contracts, _ = discover_suite_contracts(suite)
    dev = load_case_pack(dev_path)
    if dev.evaluation_set != EvaluationSetName.DEVELOPMENT:
        raise ValueError("Expected a development pack")
    validate_case_pack(dev, contracts, protocol)
    final = build_suite_case_pack(
        suite, evaluation_set=EvaluationSetName.FINAL_EVALUATION,
        seed_key=secrets.token_bytes(32), pack_id=f"vitakernels-local-{suite.name}-{secrets.token_hex(8)}",
    )
    assert_case_packs_disjoint(dev, final)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        staged = Path(temp) / final_path.name
        write_case_pack(final, staged)
        if canonical_digest(load_case_pack(staged)) != canonical_digest(final):
            raise ValueError("Case pack round-trip mismatch")
        manifest = CasePackManifest(
            schema_version=2, protocol_id=protocol.protocol_id, task_count=len(contracts),
            seed_derivation="hmac-sha256", commitment_algorithm="sha256",
            evaluation_sets_disjoint=True, packs=(_commitment(dev, dev_path), _commitment(final, staged)),
        )
        record = Path(temp) / "manifest.yaml"
        record.write_text(yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=False))
        # Exclusive links avoid replacing an existing pack during concurrent setup.
        staged.chmod(0o600)
        os.link(staged, final_path)
        try:
            os.link(record, suite.case_pack_manifest_path)
        except OSError:
            if final_path.samefile(staged):
                final_path.unlink()
            raise
    print(f"Prepared {final.pack_id} for {len(contracts)} tasks. Retain both local files on the host.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("level1", "level2"), required=True)
    prepare(get_suite_definition(parser.parse_args().suite, Path(__file__).resolve().parents[1]))
