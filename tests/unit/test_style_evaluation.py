from unittest.mock import AsyncMock, Mock

from avito_worker.application.style import load_corpus
from avito_worker.application.style_evaluation import EvaluationUsage, StyleCase, evaluate
from avito_worker.domain.batches import ListingCopy, StyledListingCopy


async def test_holds_out_duplicates_and_compares_three_versions(tmp_path):
    train = tmp_path / "train"
    holdout = tmp_path / "holdout"
    train.mkdir()
    holdout.mkdir()
    control = "Контроль\nНезависимый текст объявления"
    (holdout / "control.md").write_text(control)
    (train / "duplicate.md").write_text(control)
    (train / "example.md").write_text("Пример\nМатериал для передачи стиля")
    (tmp_path / "IMPORTANT.md").write_text("Заметка\nРедакционная памятка")
    corpus = load_corpus(tmp_path)
    assert corpus.train == ("Пример\nМатериал для передачи стиля",)
    assert corpus.holdout_files == ("holdout/control.md",)

    copy = ListingCopy(title="Куртка", main="Куртка на молнии.")
    facts = {"color": "чёрный"}
    case = StyleCase(reference=1, seed=copy, facts=facts)
    writer = Mock(compose=AsyncMock(return_value=StyledListingCopy(
        title="Чёрная куртка", main="Молния спереди.",
        audience="casual", matches="", similar_to="",
    )))
    [result] = await evaluate(writer, corpus, [case], EvaluationUsage())
    outputs = result["outputs"]
    assert result["reference_text"] == control
    assert [entry["variant"] for entry in outputs] == ["A", "B", "C"]
    assert len({entry["prompt_version"] for entry in outputs}) == 3
    for call in writer.compose.await_args_list:
        assert call.args[:3] == (copy, facts, corpus.train)
        assert control not in call.args[2]
