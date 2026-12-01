"""Count historical Stage 1 MRN overlap with extracted TRU pretraining data."""
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        yield from csv.DictReader(source)


def main():
    registry = list(read(Path("data/metadata/trufilelist_exclude_ritmo_pretraining.csv")))
    by_id = {r["studyid"].strip().casefold(): r["mrn"].strip()
             for r in registry if r["studyid"].strip()}
    cohort = Path("data/processed/ritmo_inh_stage1_4ch_imputed_v01/case_manifest_private.csv")
    patients = {by_id[Path(r["waveform_path"]).stem.casefold()] for r in read(cohort)}
    assert len(patients) == 790 and "" not in patients
    eligible = {r["accountno"].strip(): r["mrn"].strip() for r in registry
                if r["pretraining"] == "1" and not r["studyid"].strip()
                and r["mrn"].strip() in patients}
    root = Path("data/processed/tru_s1024_k120_fh60_m20_v01")
    sources = {}
    requested = 0
    for row in read(root / "sampling_manifest_private.csv"):
        patient = eligible.get(row["accountno"].strip())
        if patient is not None:
            sources[row["source_file_hash"]] = patient
            requested += 1
    used = set()
    used_files = set()
    extracted = 0
    for path in sorted((root / "parquet").glob("*.parquet")):
        for source in pq.read_table(path, columns=["source_file_hash"])[0].to_pylist():
            if source in sources:
                used.add(sources[source])
                used_files.add(source)
                extracted += 1
    print(json.dumps({
        "stage1_patients": len(patients),
        "patients_with_eligible_non_ritmo_rows": len(set(eligible.values())),
        "patients_in_sampling_manifest": len(set(sources.values())),
        "patients_in_extracted_segments": len(used),
        "source_files_in_extracted_segments": len(used_files),
        "requested_segments": requested,
        "extracted_segments": extracted,
    }, indent=2))


if __name__ == "__main__":
    main()
