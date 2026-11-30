"""Run against RITS_SOURCE inside the selected image; no model/GPU is needed.

Also executable with ``python test_full_training_native.py`` when pytest is not
installed. RITS_WORKER can select the explicitly staged standalone worker.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(os.environ.get("RITS_SOURCE"), "Requires selected native RitS runtime")
class NativeTrainingEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from rdkit import Chem

        cls.torch, cls.Chem = torch, Chem
        cls.source = Path(os.environ["RITS_SOURCE"]).resolve()
        sys.path[:0] = [str(cls.source), str(cls.source / "src")]
        worker = Path(os.environ.get(
            "RITS_WORKER",
            str(Path(__file__).parents[1] / "src/tricycle_rits/full_training.py"),
        ))
        cls.worker = _load("training_worker", worker)
        cls.native = _load("native_dpa", cls.source / "data_processing/prepare_dpa_ts_for_training.py")
        cls.inference = _load("native_infer", cls.source / "scripts/sample_transition_state.py")

    def reaction(self, smiles):
        mol = self.Chem.AddHs(self.Chem.MolFromSmiles(smiles))
        # Map order deliberately differs from SMILES order.
        for i, atom in enumerate(mol.GetAtoms()):
            atom.SetAtomMapNum((i + 3) % mol.GetNumAtoms() + 1)
        part = self.Chem.MolToSmiles(mol, canonical=False)
        return f"{part}>>{part}"

    def xyz(self, reaction, offset=0.0):
        mol, _ = self.worker._molecules(reaction)
        atoms = sorted(mol.GetAtoms(), key=lambda a: a.GetAtomMapNum())
        return f"{len(atoms)}\nfixture charge 0\n" + "\n".join(
            f"{a.GetSymbol()} {i + offset} {i % 3} {i % 5}"
            for i, a in enumerate(atoms)
        ) + "\n"

    def sample(self, reaction, offset=0.0, charge=0):
        return self.worker._prepare_sample(
            self.native, self.inference, reaction, self.xyz(reaction, offset),
            charge, self.worker._molecules(reaction),
        )

    def assert_same_condition(self, actual, expected):
        for field in ("numbers", "charges", "edge_index", "edge_attr"):
            self.assertTrue(self.torch.equal(getattr(actual, field), getattr(expected, field)), field)

    def test_e_and_z_match_inference_and_remain_distinct(self):
        conditions = []
        for smiles in ("F/C=C/Cl", "F/C=C\\Cl"):
            reaction = self.reaction(smiles)
            data = self.sample(reaction)
            expected = self.inference.process_reaction_smarts(
                *reaction.split(">>"), kekulize=True, add_stereo=True,
            )
            self.assert_same_condition(data, expected)
            self.assertTrue({5, 6} <= set(data.edge_attr.flatten().tolist()))
            # Coordinates must not be replaced by the inference zero placeholders.
            self.assertTrue(self.torch.equal(data.ts_coord[:, 0], self.torch.arange(len(data.numbers))))
            conditions.append(data)
        self.assertFalse(self.torch.equal(conditions[0].edge_attr, conditions[1].edge_attr))

    def test_target_geometry_does_not_change_stereo_conditions(self):
        from rdkit.Chem import AllChem

        for smiles in ("F/C=C/Cl", "F[C@](Cl)(Br)I", "FC(Cl)(Br)I"):
            reaction = self.reaction(smiles)
            original, translated = self.sample(reaction), self.sample(reaction, 100.0)
            self.assert_same_condition(original, translated)
            self.assertTrue(self.torch.allclose(translated.ts_coord[:, 0] - original.ts_coord[:, 0],
                                                self.torch.full((len(original.numbers),), 100.0)))
        # Reflect a nondegenerate tetrahedron: the target's handedness changes,
        # but conditioning must still come from the same mapped SMILES.
        reaction = self.reaction("F[C@](Cl)(Br)I")
        mol, _ = self.worker._molecules(reaction)
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=42), 0)
        mol = self.Chem.RenumberAtoms(mol, sorted(
            range(mol.GetNumAtoms()), key=lambda i: mol.GetAtomWithIdx(i).GetAtomMapNum(),
        ))
        coordinates = mol.GetConformer().GetPositions()
        mirrored = []
        for sign in (1, -1):
            xyz = f"{mol.GetNumAtoms()}\nfixture\n" + "\n".join(
                f"{atom.GetSymbol()} {sign * pos[0]} {pos[1]} {pos[2]}"
                for atom, pos in zip(mol.GetAtoms(), coordinates, strict=True)
            )
            mirrored.append(self.worker._prepare_sample(
                self.native, self.inference, reaction, xyz, 0, self.worker._molecules(reaction),
            ))
        self.assert_same_condition(*mirrored)
        self.assertTrue(self.torch.equal(mirrored[0].ts_coord[:, 0], -mirrored[1].ts_coord[:, 0]))
        unspecified = self.sample(self.reaction("FC(Cl)(Br)I"))
        self.assertFalse({7, 8} & set(unspecified.edge_attr.flatten().tolist()))

    def test_chirality_aromaticity_charge_and_isotopes(self):
        for smiles, charge in (("F[C@](Cl)(Br)I", 0), ("F[C@@](Cl)(Br)I", 0),
                               ("c1ccncc1", 0), ("[13CH3][NH3+]", 1)):
            reaction = self.reaction(smiles)
            data = self.sample(reaction, charge=charge)
            expected = self.inference.process_reaction_smarts(
                *reaction.split(">>"), charge=charge, kekulize=True, add_stereo=True,
            )
            self.assert_same_condition(data, expected)
            if "@" in smiles:
                self.assertTrue({7, 8} <= set(data.edge_attr.flatten().tolist()))

    def test_smiles_atom_permutation_preserves_mapped_conditions(self):
        reaction = self.reaction("F/C=C/Cl")
        mol, _ = self.worker._molecules(reaction)
        reordered = self.Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
        part = self.Chem.MolToSmiles(reordered, canonical=False)
        self.assert_same_condition(self.sample(reaction), self.sample(f"{part}>>{part}"))

    def test_full_preparation_serializes_consistent_graphs_and_preserves_targets(self):
        reactions = [self.reaction(s) for s in ("F/C=C/Cl", "F/C=C\\Cl", "F[C@](Cl)(Br)I")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export = root / "input.csv"
            with export.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["mapped_reaction_smiles", "ts_structure"])
                writer.writeheader()
                for reaction in reactions:
                    writer.writerow({"mapped_reaction_smiles": reaction, "ts_structure": self.xyz(reaction)})
            output = root / "prepared"
            manifest = self.worker.prepare_full_training(export=export, source=self.source, output=output)
            self.assertEqual(manifest["native_loader_lengths"], {"train": 3, "val": 0, "test": 0})
            self.assertEqual(manifest["rejections"], [])
            self.assertGreater(manifest["edge_label_counts"][5], 0)
            from megalodon.data.molecule_dataset import MoleculeDataset

            dataset = MoleculeDataset(str(output), "processed", "train")
            for i, reaction in enumerate(reactions):
                self.assert_same_condition(dataset[i], self.sample(reaction))
                self.assertTrue(self.torch.equal(dataset[i].ts_coord, self.sample(reaction).ts_coord))
            # Incompatible input must abort, not publish a reduced training set.
            with export.open("a", newline="") as handle:
                csv.writer(handle).writerow([reactions[0], "1\ninvalid\nC 0 0 0\n"])
            with self.assertRaisesRegex(ValueError, "no training files published"):
                self.worker.prepare_full_training(export=export, source=self.source, output=root / "bad")
            self.assertFalse((root / "bad/processed/train_h.pt").exists())
            self.assertEqual(len(json.loads((root / "bad/manifest.json").read_text())["rejections"]), 1)

    @unittest.skipUnless(os.environ.get("RITS_PREPARED_DATASET"), "No full corpus selected")
    def test_selected_full_corpus_matches_inference_and_export(self):
        """Optional exhaustive validation of an explicitly selected prepared corpus."""
        from megalodon.data.molecule_dataset import MoleculeDataset

        root = Path(os.environ["RITS_PREPARED_DATASET"])
        export = Path(os.environ["RITS_EXPORT"])
        dataset = MoleculeDataset(str(root), "processed", "train")
        cache = {}
        labels = self.torch.zeros(9, dtype=self.torch.long)
        count = 0
        with export.open(newline="") as handle:
            for i, row in enumerate(csv.DictReader(handle)):
                reaction, xyz = row["mapped_reaction_smiles"], row["ts_structure"]
                data = dataset[i]
                if reaction not in cache:
                    mols = self.worker._molecules(reaction)
                    charge = sum(a.GetFormalCharge() for a in mols[0].GetAtoms())
                    cache[reaction] = self.inference.process_reaction_smarts(
                        *reaction.split(">>"), charge=charge, kekulize=True, add_stereo=True,
                    )
                self.assert_same_condition(data, cache[reaction])
                coordinates = self.torch.tensor([
                    [float(v) for v in line.split()[1:]] for line in xyz.strip().splitlines()[2:]
                ], dtype=self.torch.float32)
                self.assertTrue(self.torch.equal(data.ts_coord, coordinates), f"TS target row {i}")
                labels += self.torch.bincount(data.edge_attr.flatten().long(), minlength=9)
                count += 1
        self.assertEqual(len(dataset), count)
        for split in ("val", "test"):
            self.assertEqual(len(MoleculeDataset(str(root), "processed", split)), 0)
        report = {
            "status": "passed", "rows": count, "unique_reactions": len(cache),
            "checks": ["saved graph equals native inference for every row",
                       "TS target exactly matches float32 export coordinates",
                       "full row count preserved", "empty validation and test splits"],
            "edge_label_counts": labels.tolist(),
            "export_sha256": hashlib.sha256(export.read_bytes()).hexdigest(),
            "dataset_sha256": hashlib.sha256((root / "processed/train_h.pt").read_bytes()).hexdigest(),
        }
        if os.environ.get("RITS_VALIDATION_REPORT"):
            Path(os.environ["RITS_VALIDATION_REPORT"]).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
