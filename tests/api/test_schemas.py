import pytest
from pydantic import ValidationError

from omr_service.api.schemas.enums import AnswerType, TaskType, TaskStatus
from omr_service.api.schemas.recognize import RecognizeRequest, QuestionAnswer
from omr_service.api.schemas.templates import GoldenTemplateRequest, ColumnConfig
from omr_service.api.schemas.tasks import CreateTaskRequest, TaskStatusResponse


def test_answer_type_enum():
    assert AnswerType.SINGLE == "single"
    assert AnswerType.MULTIPLE == "multiple"
    assert AnswerType.BLANK == "blank"
    assert AnswerType.UNKNOWN == "unknown"


def test_recognize_request_valid():
    req = RecognizeRequest(
        template_id="t-1",
        scan_image_urls=["http://x/y.jpg"],
    )
    assert req.template_id == "t-1"
    assert len(req.scan_image_urls) == 1


def test_recognize_request_empty_urls_fails():
    with pytest.raises(ValidationError):
        RecognizeRequest(template_id="t-1", scan_image_urls=[])


def test_recognize_request_missing_template_id_fails():
    with pytest.raises(ValidationError):
        RecognizeRequest(scan_image_urls=["http://x/y.jpg"])


def test_question_answer_fields():
    """QuestionAnswer 新结构：question_no/answer/status/correct"""
    a = QuestionAnswer(question_no=1, answer="A")
    assert a.answer == "A"
    assert a.status == "empty"
    assert a.correct is None


def test_column_config_default_options():
    c = ColumnConfig(
        column_id="c1",
        column_index=0,
        question_start=1,
        question_count=5,
    )
    assert c.options_per_question == 4


def test_golden_template_request_valid():
    req = GoldenTemplateRequest(
        template_id="t-1",
        template_image_url="http://x/tpl.jpg",
        columns=[ColumnConfig(
            column_id="c1", column_index=0, question_start=1, question_count=5
        )],
    )
    assert req.template_id == "t-1"


def test_golden_template_request_preserves_java_option_axis_and_reverse_q():
    """HTTP 入口不得吞掉 Java 发送的 optionAxis/reverseQ，否则竖排/倒序配置会被引擎按默认横排处理。"""
    from omr_service.core.service import normalize_columns

    raw = GoldenTemplateRequest.model_validate({
        "template_id": "2133130153012781058",
        "template_image_url": "http://x/tpl.jpg",
        "columns": [{
            "columnId": "col-0",
            "columnIndex": 0,
            "x1": 671, "y1": 456, "x2": 754, "y2": 601,
            "questionStart": 1,
            "questionCount": 4,
            "optionsPerQuestion": 4,
            "optionAxis": "y",
            "reverseQ": True,
            "pageIndex": 0,
        }],
    })
    dumped = raw.model_dump()
    col = dumped["columns"][0]
    assert col["option_axis"] == "y"
    assert col["reverse_q"] is True
    assert col["options_per_question"] == 4

    normalized = normalize_columns(dumped["columns"])[0]
    assert normalized["option_axis"] == "y"
    assert normalized["reverse_q"] is True
    assert normalized["start_q"] == 1
    assert normalized["num_q"] == 4
    assert normalized["num_options"] == 4
    assert normalized["x1"] == 671 and normalized["y2"] == 601


def test_column_config_accepts_snake_case_option_axis():
    c = ColumnConfig(
        x1=1, y1=2, x2=101, y2=202,
        question_start=5, question_count=4, options_per_question=4,
        option_axis="y", reverse_q=False,
    )
    assert c.option_axis == "y"
    assert c.reverse_q is False


def test_create_task_request_recognize():
    req = CreateTaskRequest(
        task_type=TaskType.RECOGNIZE,
        payload={
            "template_id": "t-1",
            "scan_image_urls": ["http://x.jpg"],
        },
    )
    assert req.task_type == TaskType.RECOGNIZE


def test_create_task_request_parse_template():
    req = CreateTaskRequest(
        task_type=TaskType.PARSE_TEMPLATE,
        payload={
            "template_id": "t-1",
            "template_image_url": "http://x.jpg",
            "columns": [],
        },
    )
    assert req.task_type == TaskType.PARSE_TEMPLATE


def test_task_status_response_values():
    r = TaskStatusResponse(
        task_id="t-1",
        status=TaskStatus.QUEUED,
        task_type=TaskType.RECOGNIZE,
        created_at="2026-07-28T10:00:00Z",
    )
    assert r.status == TaskStatus.QUEUED
