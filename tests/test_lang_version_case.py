"""dnalang `lang dna 0.5`: signal names and gene ids in triggers keep their case (dnalang-core
SEMANTICS.md S9). 0.4 genomes keep the case-folding rule, their fingerprint and their dict form."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from organism_sim.agent import LCSAgent  # noqa: E402
from organism_sim.chat_bridge import Runtime, gate  # noqa: E402
from organism_sim.grn import GRN, genome_to_dna  # noqa: E402
from organism_sim.spec import Genome, parse_dna  # noqa: E402

pytest.importorskip("dnalang.parser").STRICT_VERSIONS  # needs dnalang with language versions
try:
    from dnalang.regulation import Trigger
    Trigger.parse("on_signal X", fold_case=False)
except TypeError:  # pragma: no cover - dnalang before fold_case
    pytest.skip("dnalang without Trigger.parse(fold_case=...)", allow_module_level=True)

BODY = """organism T {
  genome {
    gene a { id: "A", trigger: "on_genesis", action: "(seq (emit Sig) (emit low))" }
    gene b { id: "B", trigger: "On_Signal Sig", action: "(emit x)" }
    gene c { id: "C", trigger: "on_signal sig", action: "(emit x)" }
    gene d { id: "g4", trigger: "continuous", action: "(emit x)" }
    gene e { id: "E", trigger: "after g4", action: "(emit x)" }
  }
}"""
STRICT = "lang dna 0.5;\n" + BODY


def _agent():
    return LCSAgent("G", 6, ["(emit 0)", "(emit 1)"], seed=0)


def _run(genome, ticks=2):
    grn = GRN(genome, _agent(), seed=0)
    out = []
    for _ in range(ticks):
        grn.observe(1.0, False)
        out.append(grn.step())
    return out


def test_0_5_genome_keeps_trigger_name_case():
    g = parse_dna(STRICT).genome
    assert g.case_sensitive_names and g.to_dict()["case_sensitive_names"] is True
    assert _run(g) == [["A", "g4"], ["B", "g4", "E"]]   # "Sig" fires B only; "after g4" finds g4


def test_0_4_genome_is_unchanged():
    g = parse_dna(BODY.replace('"after g4"', '"after G4"').replace('id: "g4"', 'id: "G4"')).genome
    assert g.case_sensitive_names is False and "case_sensitive_names" not in g.to_dict()
    assert _run(g) == [["A", "G4"], ["G4", "E"]]       # on_signal Sig is read as "sig": nothing fires B or C
    plain = Genome(genes=g.genes, version=g.version, purpose=g.purpose)
    assert g.fingerprint() == plain.fingerprint()       # 0.4 identity unchanged
    strict = Genome(genes=g.genes, version=g.version, purpose=g.purpose, case_sensitive_names=True)
    assert strict.fingerprint() != g.fingerprint()


def test_round_trip_through_dna_and_dict():
    g = parse_dna(STRICT).genome
    src = genome_to_dna(g, "T2", header=("round trip",))
    assert "lang dna 0.5;" in src and "lang dna" not in genome_to_dna(Genome(genes=g.genes), "T3")
    back = parse_dna(src).genome
    assert back.case_sensitive_names and [x.trigger for x in back.genes] == [x.trigger for x in g.genes]
    assert Genome.from_dict(g.to_dict()).case_sensitive_names


def test_strict_file_never_falls_back_to_the_regex_reader():
    bad = STRICT.replace('gene a { id: "A",', 'gene a { id: "A", id: "A2",')   # duplicate key: error under 0.5
    with pytest.raises(Exception, match="duplicate"):
        parse_dna(bad)
    assert parse_dna(BODY.replace('gene a { id: "A",', 'gene a { id: "A", id: "A2",'))  # 0.4: warning only


def test_evolution_operators_carry_the_rule():
    g = parse_dna(STRICT).genome
    rng = np.random.default_rng(0)
    assert GRN.mutate(g, rng, rate=1.0).case_sensitive_names
    assert GRN.crossover(g, g, rng).case_sensitive_names
    with pytest.raises(ValueError, match="different dnalang versions"):
        GRN.crossover(g, Genome(genes=g.genes), rng)
    grn = GRN(g, _agent(), seed=0)
    added = parse_dna("lang dna 0.5;\n" + 'organism P { genome { gene f { id: "F", trigger: "on_signal Sig", action: "(emit y)" } } }').genome.genes
    grn.add_genes(added)
    assert grn.genome.case_sensitive_names and grn.triggers["F"].ref == "Sig"


def test_gate_rejects_a_proposal_with_another_case_rule():
    rt = Runtime.demo(seed=0)
    proposal = 'organism P { genome { gene f { id: "Z9", trigger: "continuous", action: "(emit y)" } } }'
    assert gate(proposal, rt.grn).ok                          # live demo genome is 0.4
    res = gate("lang dna 0.5;\n" + proposal, rt.grn)
    assert not res.ok and "dnalang version differs" in res.errors[0]
