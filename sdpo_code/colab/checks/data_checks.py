"""C-004 stub-builder check (notebook cell 10).

Extracted from the definition cells of sdpo_code_colab_execution.ipynb; the notebook imports this module.
"""

from ..data import build_mbpp_items, build_stub_prompt
from ..grading import mbpp_reward
from ..verification import run_check, VERIFICATION_TABLE


def check_stub_builder() -> None:
    code = "import re\nfrom math import sqrt\ndef helper(x):\n    return x\ndef remove_Occ(s, ch='l', *rest):\n    return s\n"
    stub = build_stub_prompt("Remove first and last occurrence of a\ngiven character.", code,
                             ['assert remove_Occ("hello","l") == "heo"'])
    assert stub["entry_point"] == "remove_Occ"
    assert stub["prompt"].startswith("import re\nfrom math import sqrt\n\n\ndef remove_Occ(s, ch='l', *rest):\n"), stub["prompt"]
    assert 'assert remove_Occ("hello","l") == "heo"' in stub["prompt"] and stub["prompt"].endswith('    """\n')
    tricky = build_stub_prompt('Match "a""" and a\\d', "def f(x):\n\treturn x\n", ["assert f(1)==1"])
    compile(tricky["prompt"] + "    return x\n", "<t>", "exec")
    items, skipped = build_mbpp_items([
        {"task_id": 601, "text": "Square it.", "code": "def sq(x):\n    return x*x", "test_list": ["assert sq(3) == 9"]},
        {"task_id": 602, "text": "Broken.", "code": "def (:", "test_list": ["assert g(1)"]},
        {"task_id": 603, "text": "No match.", "code": "def h(x):\n    return x", "test_list": ["assert other(1) == 1"]},
    ])
    assert [item["task_id"] for item in items] == ["MBPP/601"]
    assert skipped == {"reference_does_not_parse": 1, "no_tested_function": 1}, skipped
    assert mbpp_reward(items[0], "    return x * x\n", 8.0)["status"] == "pass"


def run_data_checks() -> None:
    """Run the C4 check."""
    run_check("C4-STUB", "MBPP stub builder", "stub compiles with imports and signature; unusable items are counted",
              "build_mbpp_items", "O", check_stub_builder)
    row = VERIFICATION_TABLE[-1]
    print(f"{row['criterion']:<12} {row['status']:<8} {row['check']}" + (f" -> {row['detail']}" if row["detail"] else ""))
