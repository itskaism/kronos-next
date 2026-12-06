"""'Total Training Time' in the CSV tokenizer trainer (upstream pull request #402).

The epoch summary printed the time since the start of the epoch under both labels.  The training loop
needs CUDA, so the test reads the source: the total must be measured from a clock that is started before
the epoch loop and is not restarted inside it.
"""
import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "finetune_csv" / "finetune_tokenizer.py"


def names_in(node):
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def test_total_training_time_is_measured_from_before_the_epoch_loop():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "train_tokenizer")
    loop = next(node for node in function.body if isinstance(node, ast.For) and getattr(node.target, "id", "") == "epoch")

    totals = [value for joined in ast.walk(loop) if isinstance(joined, ast.JoinedStr)
              for index, part in enumerate(joined.values)
              if isinstance(part, ast.Constant) and "Total Training Time" in str(part.value)
              for value in joined.values[index + 1:index + 2]]
    assert len(totals) == 1, "the epoch summary reports the total once"
    clocks = names_in(totals[0]) - {"format_time", "time"}
    assert len(clocks) == 1, clocks
    clock = clocks.pop()

    assigned_in_loop = {target.id for node in ast.walk(loop) if isinstance(node, ast.Assign)
                        for target in node.targets if isinstance(target, ast.Name)}
    assert clock not in assigned_in_loop, f"{clock} restarts every epoch"
    before_loop = function.body[:function.body.index(loop)]
    assigned_before = {target.id for statement in before_loop for node in ast.walk(statement) if isinstance(node, ast.Assign)
                       for target in node.targets if isinstance(target, ast.Name)}
    assert clock in assigned_before

    epoch_parts = [value for joined in ast.walk(loop) if isinstance(joined, ast.JoinedStr)
                   for index, part in enumerate(joined.values)
                   if isinstance(part, ast.Constant) and "Epoch Time" in str(part.value)
                   for value in joined.values[index + 1:index + 2]]
    assert epoch_parts and names_in(epoch_parts[0]) != names_in(totals[0])
